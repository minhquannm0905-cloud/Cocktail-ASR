"""REST API for the internal transcription service.

    cocktail serve --segmentation best.ckpt [--guard full] [--llm Qwen/Qwen2.5-7B-Instruct]
    cocktail serve --fake            # CPU, fake models: API / integration tests

Endpoints (all under /v1 need header X-API-Key when COCKTAIL_API_KEY is set)
    GET    /healthz                         liveness + queue length
    POST   /v1/jobs                         multipart: file, num_speakers?, separate, summarize, redact
    GET    /v1/jobs/{id}                    status: queued | running | done | failed (+ result)
    GET    /v1/jobs/{id}/transcript?format=txt|srt|json
    DELETE /v1/jobs/{id}                    delete every file of the job now

Data handling (privacy by design for meeting recordings)
- everything runs on the host: no audio or text is sent to third-party services
  (the LLM for summaries is a local model as well);
- the uploaded audio is deleted as soon as the job finishes, success or not;
- transcripts are masked by default (phones, e-mails, ID / account numbers);
- results are kept `retention_hours` (default 24 h) and then purged; DELETE purges at once;
- logs carry job ids, durations and counts only, never transcript text.

One worker thread processes jobs in order: the models share one or two GPUs.
"""

from __future__ import annotations

import json
import logging
import queue
import shutil
import threading
import time
import uuid
from dataclasses import dataclass, field
from pathlib import Path

from fastapi import Depends, FastAPI, File, Form, Header, HTTPException, UploadFile
from fastapi.responses import HTMLResponse, JSONResponse, PlainTextResponse, Response

log = logging.getLogger("cocktail.api")

ALLOWED_EXT = {".wav", ".mp3", ".m4a", ".flac", ".ogg", ".opus", ".aac", ".mp4", ".webm"}


@dataclass
class Job:
    id: str
    created: float
    opts: dict
    status: str = "queued"          # queued | running | done | failed
    stage: str = "queued"
    error: str | None = None
    result: dict | None = None
    dir: Path | None = None
    timings: dict = field(default_factory=dict)


class Engine:
    """Loaded models + the per-job processing function (independent of HTTP)."""

    def __init__(self, models, nonspeech=None, llm=None):
        self.models, self.nonspeech, self.llm = models, nonspeech, llm

    def process(self, job: Job, audio: Path, on_stage=lambda s: None) -> dict:
        from cocktail.pipeline.diarize import load_rttm, overlap_regions
        from cocktail.pipeline.run import _fmt, process_file
        from cocktail.privacy import redact_segments
        from cocktail.summarize import speaker_names

        m, o, out = self.models, job.opts, job.dir
        on_stage("transcribing")
        stats = process_file(audio, "job", m.diarizers[m.default_diarizer], m.separator if o["separate"] else None,
                             m.asr, mode="overlap" if o["separate"] else "none", out=out / "work",
                             num_speakers=o.get("num_speakers"), nonspeech=self.nonspeech)
        seglst = json.loads((out / "work" / "seglst" / "job.json").read_text(encoding="utf-8"))
        names = speaker_names(seglst)
        segs = [{"speaker": names[s["speaker"]], "start": s["start_time"], "end": s["end_time"], "text": s["words"]}
                for s in sorted(seglst, key=lambda s: s["start_time"]) if s["words"].strip()]
        redacted = {}
        if o["redact"]:
            segs, redacted = redact_segments(segs, key="text")
        rttm = out / "work" / "rttm" / "job.rttm"
        n_ov = len(overlap_regions(load_rttm(rttm, "job"))) if rttm.exists() and rttm.stat().st_size else 0
        result = {
            "duration": stats["duration"], "speakers": len(names), "overlap_regions": n_ov,
            "segments": segs, "timing": stats["time"], "rtf": stats["rtf"],
            "guard": {"asr": stats.get("guard"), "nonspeech_dropped": stats.get("nonspeech_dropped")},
            "privacy": {"redaction": o["redact"], "masked": redacted},
            "model": {"diarizer": m.default_diarizer, "asr": m.asr_name},
        }
        if o["summarize"]:
            if self.llm is None:
                result["summary"] = None
                result["summary_error"] = "server started without --llm"
            else:
                on_stage("summarizing")
                from cocktail.summarize import summarize

                t = time.time()
                # summarise the masked text: personal data never reaches the LLM prompt either
                seg_for_llm = [{"speaker": s["speaker"], "start_time": s["start"], "end_time": s["end"], "words": s["text"]}
                               for s in segs]
                result["summary"] = summarize(seg_for_llm, self.llm)
                result["timing"]["summary"] = round(time.time() - t, 2)
        (out / "transcript.txt").write_text(
            "".join(f"[{_fmt(s['start'])} - {_fmt(s['end'])}] {s['speaker']}: {s['text']}\n" for s in segs), encoding="utf-8")
        (out / "transcript.srt").write_text(
            "".join(f"{i}\n{_fmt(s['start'], True)} --> {_fmt(s['end'], True)}\n[{s['speaker']}] {s['text']}\n\n"
                    for i, s in enumerate(segs, 1)), encoding="utf-8")
        (out / "result.json").write_text(json.dumps(result, ensure_ascii=False, indent=1), encoding="utf-8")
        shutil.rmtree(out / "work", ignore_errors=True)   # intermediate audio / separated streams
        return result


class JobQueue:
    def __init__(self, engine: Engine, root: Path, retention_hours: float = 24.0):
        self.engine, self.root, self.retention = engine, Path(root), retention_hours * 3600
        self.root.mkdir(parents=True, exist_ok=True)
        self.jobs: dict[str, Job] = {}
        self.q: queue.Queue[str] = queue.Queue()
        self.lock = threading.Lock()
        self.worker = threading.Thread(target=self._loop, daemon=True, name="cocktail-worker")
        self.worker.start()

    def submit(self, data: bytes, filename: str, opts: dict) -> Job:
        jid = uuid.uuid4().hex[:16]
        job = Job(jid, time.time(), opts, dir=self.root / jid)
        job.dir.mkdir(parents=True)
        (job.dir / ("input" + Path(filename).suffix.lower())).write_bytes(data)
        with self.lock:
            self.jobs[jid] = job
        self.q.put(jid)
        log.info("job %s queued (%d bytes)", jid, len(data))
        return job

    def delete(self, jid: str) -> bool:
        with self.lock:
            job = self.jobs.pop(jid, None)
        if job is None:
            return False
        shutil.rmtree(job.dir, ignore_errors=True)
        log.info("job %s deleted on request", jid)
        return True

    def purge_expired(self) -> int:
        now, gone = time.time(), []
        with self.lock:
            for jid, j in list(self.jobs.items()):
                if j.status in ("done", "failed") and now - j.created > self.retention:
                    gone.append(self.jobs.pop(jid))
        for j in gone:
            shutil.rmtree(j.dir, ignore_errors=True)
        if gone:
            log.info("purged %d expired jobs", len(gone))
        return len(gone)

    def _loop(self):
        while True:
            try:
                jid = self.q.get(timeout=60)
            except queue.Empty:
                self.purge_expired()
                continue
            job = self.jobs.get(jid)
            if job is None:           # deleted while queued
                continue
            audio = next(job.dir.glob("input.*"), None)
            t0 = time.time()
            job.status = "running"
            try:
                job.result = self.engine.process(job, audio, on_stage=lambda s: setattr(job, "stage", s))
                job.status, job.stage = "done", "done"
            except Exception as e:  # noqa: BLE001 - reported to the client, the service keeps running
                job.status, job.stage, job.error = "failed", "failed", f"{type(e).__name__}: {e}"
                log.exception("job %s failed", jid)
            finally:
                if audio is not None:
                    audio.unlink(missing_ok=True)     # the recording is never kept
                job.timings["total"] = round(time.time() - t0, 2)
                log.info("job %s %s in %.1f s", jid, job.status, job.timings["total"])
                self.purge_expired()


def create_app(jobs: JobQueue, api_key: str | None = None, max_mb: float = 200.0):
    app = FastAPI(title="Cocktail-ASR", version="1.0",
                  description="Phiên âm hội thoại nhiều người nói tiếng Việt: ai nói gì, lúc nào.")

    def auth(x_api_key: str | None = Header(default=None)):
        if api_key and x_api_key != api_key:
            raise HTTPException(401, "missing or wrong X-API-Key")

    def get(jid: str) -> Job:
        job = jobs.jobs.get(jid)
        if job is None:
            raise HTTPException(404, "job not found (unknown, deleted or expired)")
        return job

    @app.get("/", response_class=HTMLResponse, include_in_schema=False)
    def index():
        # web UI: a static page that calls the API below with the user's X-API-Key
        from cocktail.webui import PAGE

        return HTMLResponse(PAGE)

    @app.get("/healthz")
    def healthz():
        return {"status": "ok", "queued": jobs.q.qsize(),
                "jobs": {s: sum(j.status == s for j in jobs.jobs.values()) for s in ("queued", "running", "done", "failed")}}

    @app.post("/v1/jobs", status_code=202, dependencies=[Depends(auth)])
    async def create_job(file: UploadFile = File(...), num_speakers: int | None = Form(None),
                         separate: bool = Form(True), summarize: bool = Form(False), redact: bool = Form(True)):
        ext = Path(file.filename or "").suffix.lower()
        if ext not in ALLOWED_EXT:
            raise HTTPException(415, f"unsupported file type {ext!r}; allowed: {sorted(ALLOWED_EXT)}")
        if num_speakers is not None and not 1 <= num_speakers <= 10:
            raise HTTPException(422, "num_speakers must be between 1 and 10")
        data = await file.read()
        if len(data) > max_mb * 1024 * 1024:
            raise HTTPException(413, f"file larger than {max_mb:.0f} MB")
        if not data:
            raise HTTPException(422, "empty file")
        job = jobs.submit(data, file.filename, {"num_speakers": num_speakers, "separate": separate,
                                                "summarize": summarize, "redact": redact})
        return {"job_id": job.id, "status": job.status}

    @app.get("/v1/jobs/{jid}", dependencies=[Depends(auth)])
    def job_status(jid: str):
        j = get(jid)
        body = {"job_id": j.id, "status": j.status, "stage": j.stage, "created_at": j.created, "options": j.opts}
        if j.status == "done":
            body["result"] = j.result
        if j.status == "failed":
            body["error"] = j.error
        return JSONResponse(body)

    @app.get("/v1/jobs/{jid}/transcript", dependencies=[Depends(auth)])
    def transcript(jid: str, format: str = "txt"):
        j = get(jid)
        if j.status != "done":
            raise HTTPException(409, f"job is {j.status}")
        if format == "json":
            return JSONResponse(j.result["segments"])
        if format not in ("txt", "srt"):
            raise HTTPException(422, "format must be txt, srt or json")
        return PlainTextResponse((j.dir / f"transcript.{format}").read_text(encoding="utf-8"))

    @app.delete("/v1/jobs/{jid}", status_code=204, dependencies=[Depends(auth)])
    def delete(jid: str):
        if not jobs.delete(jid):
            raise HTTPException(404, "job not found")
        return Response(status_code=204)

    return app


def main(a) -> None:
    import os
    import tempfile

    import uvicorn

    from cocktail.app import Models

    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(name)s %(message)s")
    models = Models(a)
    nonspeech = llm = None
    if not a.fake and a.guard in ("text", "full"):
        from cocktail.pipeline.guard import GuardedASR

        models.asr = GuardedASR(models.asr)
    if not a.fake and a.guard == "full":
        from cocktail.pipeline.guard import NonSpeechFilter

        nonspeech = NonSpeechFilter(device=a.asr_device)
    if a.llm:
        if a.fake or a.llm == "dummy":
            from cocktail.summarize import DummyLLM

            llm = DummyLLM()
        else:
            from cocktail.summarize import LocalLLM

            print(f">> loading LLM {a.llm}")
            llm = LocalLLM(a.llm, device=a.llm_device)
    root = Path(a.work_dir or Path(tempfile.gettempdir()) / "cocktail_api")
    jobs = JobQueue(Engine(models, nonspeech, llm), root, a.retention_hours)
    app = create_app(jobs, api_key=os.environ.get("COCKTAIL_API_KEY"), max_mb=a.max_mb)
    uvicorn.run(app, host=a.host, port=a.port, log_level="info")
