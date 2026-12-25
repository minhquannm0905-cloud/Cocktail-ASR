"""API end to end with fake models (CPU): upload -> poll -> transcript -> delete."""

import argparse
import io
import time

import numpy as np
import soundfile as sf
from fastapi.testclient import TestClient

from cocktail import SAMPLE_RATE as SR
from cocktail.api import Engine, JobQueue, create_app
from cocktail.app import Models
from cocktail.summarize import DummyLLM


def _wav() -> bytes:
    rng = np.random.default_rng(0)
    t = np.arange(int(1.6 * SR)) / SR
    parts = []
    for k in range(6):
        parts.append((0.3 * np.sin(2 * np.pi * (180 + 70 * k) * t) * np.hanning(len(t))).astype(np.float32))
        parts.append((0.001 * rng.standard_normal(int(0.4 * SR))).astype(np.float32))
    buf = io.BytesIO()
    sf.write(buf, np.concatenate(parts), SR, format="WAV")
    return buf.getvalue()


def _client(tmp_path, key=None, retention=24.0):
    models = Models(argparse.Namespace(fake=True))
    jobs = JobQueue(Engine(models, llm=DummyLLM()), tmp_path, retention_hours=retention)
    return TestClient(create_app(jobs, api_key=key)), jobs


def _wait(c, jid, headers=None):
    for _ in range(100):
        r = c.get(f"/v1/jobs/{jid}", headers=headers).json()
        if r["status"] in ("done", "failed"):
            return r
        time.sleep(0.05)
    raise AssertionError("job did not finish")


def test_full_flow(tmp_path):
    c, jobs = _client(tmp_path)
    r = c.post("/v1/jobs", files={"file": ("hop.wav", _wav(), "audio/wav")}, data={"summarize": "true"})
    assert r.status_code == 202
    jid = r.json()["job_id"]
    body = _wait(c, jid)
    assert body["status"] == "done", body
    res = body["result"]
    assert res["speakers"] >= 1 and res["segments"] and res["privacy"]["redaction"] is True
    assert res["summary"]["meta"]["model"] == "dummy"
    assert not list((tmp_path / jid).glob("input.*")), "uploaded audio must be deleted after processing"
    assert not (tmp_path / jid / "work").exists(), "intermediate files must be deleted"
    assert "Người 1" in c.get(f"/v1/jobs/{jid}/transcript?format=txt").text
    assert "-->" in c.get(f"/v1/jobs/{jid}/transcript?format=srt").text
    assert c.delete(f"/v1/jobs/{jid}").status_code == 204
    assert not (tmp_path / jid).exists()
    assert c.get(f"/v1/jobs/{jid}").status_code == 404


def test_auth_and_validation(tmp_path):
    c, _ = _client(tmp_path, key="secret")
    files = {"file": ("hop.wav", _wav(), "audio/wav")}
    assert c.post("/v1/jobs", files=files).status_code == 401
    h = {"X-API-Key": "secret"}
    assert c.post("/v1/jobs", files={"file": ("x.exe", b"MZ", "application/octet-stream")}, headers=h).status_code == 415
    assert c.post("/v1/jobs", files=files, data={"num_speakers": "50"}, headers=h).status_code == 422
    assert c.get("/healthz").json()["status"] == "ok"


def test_retention_purge(tmp_path):
    """retention 0 h: the worker purges the job right after it finishes."""
    c, jobs = _client(tmp_path, retention=0.0)
    jid = c.post("/v1/jobs", files={"file": ("hop.wav", _wav(), "audio/wav")}).json()["job_id"]
    for _ in range(200):
        if c.get(f"/v1/jobs/{jid}").status_code == 404:
            break
        time.sleep(0.05)
    assert c.get(f"/v1/jobs/{jid}").status_code == 404 and not (tmp_path / jid).exists()


def test_web_ui_served_without_key(tmp_path):
    # the page itself is public (no data in it); every API call it makes still needs the key
    c, _ = _client(tmp_path, key="s3cret")
    r = c.get("/")
    assert r.status_code == 200 and "text/html" in r.headers["content-type"]
    assert "/v1/jobs" in r.text and "X-API-Key" in r.text
    assert c.get("/v1/jobs/x").status_code == 401
