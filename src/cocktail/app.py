"""Gradio demo: multi-speaker audio in, "who said what, when" out.

    cocktail demo --segmentation <best.ckpt> [--asr-model DIR] [--share]
    cocktail demo --fake            # laptop UI test: no model download, CPU only

All processing goes through `cocktail.pipeline.run.process_file`; this module only
loads the models once, calls it per request (each request writes to its own temp
dir) and turns its outputs (seglst, rttm, separated windows) into UI elements.

--fake swaps in IdentitySeparator + DummyASR + an energy-based toy diarizer, so the
whole UI can be clicked through without a GPU or Hugging Face access.
"""

from __future__ import annotations

import html
import json
import shutil
import tempfile
import time
from pathlib import Path

import numpy as np
from pyannote.core import Annotation, Segment

from cocktail import SAMPLE_RATE as SR
from cocktail.data.audio import energy_segments, load_audio
from cocktail.pipeline.diarize import load_rttm, overlap_regions
from cocktail.pipeline.run import _fmt, process_file

# no red: red marks overlap regions on the timeline
COLORS = ["#1f77b4", "#2ca02c", "#9467bd", "#ff7f0e", "#17becf", "#8c564b", "#e377c2", "#bcbd22"]
MAX_SEP_PLAYERS = 6  # 3 overlap regions x 2 streams
BASE, FINE = "Pretrained", "Fine-tuned"


# ------------------------------------------------------------------ fake models
class FakeDiarizer:
    """Toy diarizer for UI tests: energy VAD, segments dealt round-robin to N speakers,
    each one running `overlap` seconds into the next, so overlap regions exist."""

    def __init__(self, overlap: float = 0.6, shift: int = 0):
        self.overlap, self.shift = overlap, shift

    def __call__(self, audio_path: str, uri: str, num_speakers: int | None = None, **_) -> Annotation:
        x = load_audio(audio_path)
        segs = energy_segments(x, min_gap=0.25) or [(0.0, len(x) / SR)]
        n = num_speakers or 2
        total = len(x) / SR
        ann = Annotation(uri=uri)
        for i, (s, e) in enumerate(segs):
            # run on into the next segment (whatever the pause), so speakers overlap there
            end = segs[i + 1][0] + self.overlap if i + 1 < len(segs) else e
            ann[Segment(s, min(total, max(e, end))), i] = f"SPEAKER_{(i + self.shift) % n:02d}"
        return ann


# ------------------------------------------------------------------ models
class Models:
    """Everything loaded once at startup and shared by all requests."""

    def __init__(self, a):
        self.fake = a.fake
        if a.fake:
            from cocktail.pipeline.asr import DummyASR
            from cocktail.pipeline.separate import IdentitySeparator

            self.diarizers = {BASE: FakeDiarizer(overlap=0.3), FINE: FakeDiarizer(overlap=0.6)}
            self.separator, self.asr = IdentitySeparator(), DummyASR()
            self.asr_name = "dummy"
            return

        import torch

        from cocktail.pipeline.asr import build_asr
        from cocktail.pipeline.diarize import PyannoteDiarizer
        from cocktail.pipeline.separate import build_separator

        print(">> loading diarization (pretrained)")
        base = PyannoteDiarizer(a.pipeline, None, a.device, a.hf_token)
        self.diarizers = {BASE: base}
        if a.segmentation:
            print(f">> loading diarization (fine-tuned segmentation {a.segmentation})")
            self.diarizers[FINE] = PyannoteDiarizer(a.pipeline, a.segmentation, a.device, a.hf_token)
        print(">> loading separator")
        self.separator = build_separator("sepformer", a.sep_model, a.device)
        asr_device = a.asr_device or a.device
        if asr_device is None and torch.cuda.device_count() > 1:  # Kaggle T4 x2: ASR on the 2nd GPU
            asr_device = "cuda:1"
        print(f">> loading ASR ({a.asr_model or 'default'})")
        self.asr = build_asr(a.asr, a.asr_model, asr_device, a.batch_size, a.language)
        self.asr_name = a.asr_model or ("vinai/PhoWhisper-large" if a.asr == "transformers" else a.asr)

    @property
    def default_diarizer(self) -> str:
        return FINE if FINE in self.diarizers else BASE


# ------------------------------------------------------------------ one request
def _mmss(t: float) -> str:
    m, s = divmod(int(t), 60)
    return f"{m:02d}:{s:02d}"


def _speaker_names(seglst: list[dict], ann: Annotation) -> dict[str, str]:
    """SPEAKER_xx -> 'Người k', numbered by first appearance."""
    order = []
    for s in sorted(seglst, key=lambda s: s["start_time"]) + [
        {"speaker": l, "start_time": seg.start} for seg, _, l in ann.itertracks(yield_label=True)
    ]:
        if s["speaker"] not in order:
            order.append(s["speaker"])
    return {spk: f"Người {i + 1}" for i, spk in enumerate(order)}


def _transcript_html(seglst, names, colors) -> str:
    rows = []
    for s in seglst:
        if not s["words"]:
            continue
        name = names[s["speaker"]]
        rows.append(
            f'<div style="margin:2px 0"><span style="color:#888;font-family:monospace">'
            f'[{_mmss(s["start_time"])} - {_mmss(s["end_time"])}]</span> '
            f'<b style="color:{colors[s["speaker"]]}">{html.escape(name)}:</b> {html.escape(s["words"])}</div>'
        )
    return "\n".join(rows) or "<i>Không nhận ra lời nói nào.</i>"


def _timeline(ann: Annotation, names, colors, duration: float, title: str):
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    spks = sorted(names, key=lambda s: names[s])
    fig, ax = plt.subplots(figsize=(10, 0.6 * len(spks) + 1.2))
    for reg in overlap_regions(ann):
        ax.axvspan(reg.start, reg.end, color="red", alpha=0.18, lw=0)
    for row, spk in enumerate(spks):
        bars = [(seg.start, seg.duration) for seg in ann.label_timeline(spk).support()]
        ax.broken_barh(bars, (row - 0.35, 0.7), color=colors[spk])
    ax.set_yticks(range(len(spks)), [names[s] for s in spks])
    ax.set_ylim(-0.6, len(spks) - 0.4)
    ax.invert_yaxis()
    ax.set_xlim(0, max(duration, 1e-3))
    ax.set_xlabel("thời gian (giây)  ·  vùng đỏ = nhiều người nói chồng")
    ax.set_title(title, fontsize=10)
    ax.grid(axis="x", alpha=0.3)
    fig.tight_layout()
    plt.close(fig)
    return fig


def transcribe(models: Models, audio_path: str, diarizer: str, num_speakers: int | None, separate: bool,
               work_root: Path) -> dict:
    """Run the pipeline on one file; return everything the UI shows."""
    out = Path(tempfile.mkdtemp(prefix="req_", dir=work_root))
    uri = "demo"
    stats = process_file(
        audio_path, uri, models.diarizers[diarizer], models.separator if separate else None, models.asr,
        mode="overlap" if separate else "none", out=out, num_speakers=num_speakers, save_sep=True,
    )
    seglst = json.loads((out / "seglst" / f"{uri}.json").read_text(encoding="utf-8"))
    ann = load_rttm(out / "rttm" / f"{uri}.rttm", uri) if (out / "rttm" / f"{uri}.rttm").stat().st_size else Annotation(uri=uri)
    names = _speaker_names(seglst, ann)
    colors = {spk: COLORS[(int(n.split()[-1]) - 1) % len(COLORS)] for spk, n in names.items()}

    # downloads: same text as the UI (Người k), not the raw SPEAKER_xx labels
    said = [s for s in seglst if s["words"]]
    txt, srt = out / "transcript.txt", out / "transcript.srt"
    txt.write_text("".join(f"[{_mmss(s['start_time'])} - {_mmss(s['end_time'])}] {names[s['speaker']]}: {s['words']}\n"
                           for s in said), encoding="utf-8")
    srt.write_text("".join(f"{i}\n{_fmt(s['start_time'], True)} --> {_fmt(s['end_time'], True)}\n"
                           f"[{names[s['speaker']]}] {s['words']}\n\n" for i, s in enumerate(said, 1)), encoding="utf-8")

    # separated streams of the first overlap regions
    players = []
    sep_json = out / "sep" / uri / "sep.json"
    if sep_json.exists():
        regions = []
        for e in json.loads(sep_json.read_text(encoding="utf-8")):
            key = (e["start"], e["end"])
            if key not in regions:
                regions.append(key)
            k = regions.index(key)
            if k < MAX_SEP_PLAYERS // 2:
                label = f"Vùng chồng {k + 1} ({e['start']:.1f}-{e['end']:.1f} s) · {names.get(e['speaker'], e['speaker'])}"
                players.append((str(out / "sep" / uri / e["file"]), label))

    n_ov = len(overlap_regions(ann))
    summary = (f"{diarizer} · {stats['duration']:.1f} s audio · {len(names)} người nói · {n_ov} vùng chồng · "
               f"tách giọng {'bật' if separate else 'tắt'} · xử lý {stats['time']['total']:.1f} s "
               f"(diarization {stats['time']['diarization']:.1f}, tách {stats['time']['separation']:.1f}, "
               f"ASR {stats['time']['asr']:.1f})")
    return {
        "html": _transcript_html(seglst, names, colors),
        "plot": _timeline(ann, names, colors, stats["duration"], summary.split(" · ")[0]),
        "txt": str(txt), "srt": str(srt), "players": players, "summary": summary, "out": out,
    }


def _cleanup(work_root: Path, keep_hours: float = 2.0) -> None:
    """Drop request dirs older than a few hours (a public demo should not fill the disk)."""
    now = time.time()
    for d in work_root.glob("req_*"):
        if now - d.stat().st_mtime > keep_hours * 3600:
            shutil.rmtree(d, ignore_errors=True)


def _n_spk(choice) -> int | None:
    return None if choice in (None, "", "Tự động") else int(choice)


# ------------------------------------------------------------------ UI
def build_ui(models: Models, work_root: Path):
    import gradio as gr

    diar_choices = list(models.diarizers)
    can_compare = len(diar_choices) > 1
    spk_choices = ["Tự động"] + [str(i) for i in range(1, 7)]

    def on_run(audio, diar, n_spk, sep):
        if not audio:
            raise gr.Error("Hãy tải lên một file âm thanh hoặc ghi âm trước.")
        _cleanup(work_root)
        r = transcribe(models, audio, diar, _n_spk(n_spk), sep, work_root)
        audio_updates = []
        for i in range(MAX_SEP_PLAYERS):
            if i < len(r["players"]):
                audio_updates.append(gr.update(value=r["players"][i][0], label=r["players"][i][1], visible=True))
            else:
                audio_updates.append(gr.update(value=None, visible=False))
        note = "" if r["players"] else ("*Không có vùng nói chồng nào được tách.*" if sep else "*Tách giọng đang tắt.*")
        return [r["summary"], r["html"], r["plot"], [r["txt"], r["srt"]], note, *audio_updates]

    def on_compare(audio, n_spk, sep):
        if not audio:
            raise gr.Error("Hãy tải lên một file âm thanh hoặc ghi âm trước.")
        if not can_compare:
            raise gr.Error("Chế độ so sánh cần checkpoint fine-tune: chạy lại với --segmentation <ckpt>.")
        _cleanup(work_root)
        a = transcribe(models, audio, BASE, _n_spk(n_spk), sep, work_root)
        b = transcribe(models, audio, FINE, _n_spk(n_spk), sep, work_root)
        return [a["summary"], a["html"], a["plot"], b["summary"], b["html"], b["plot"]]

    header = (
        "# Cocktail-ASR: ai nói gì, lúc nào\n"
        "Tải lên đoạn hội thoại nhiều người (wav / mp3 / m4a) hoặc ghi âm trực tiếp. Hệ thống phân đoạn người nói "
        "(pyannote, segmentation fine-tune trên ViMix), tách giọng **chỉ ở vùng nói chồng** (SepFormer) rồi nhận "
        f"dạng tiếng Việt (ASR: `{models.asr_name}`)."
    )
    if models.fake:
        header += "\n\n> **Chế độ --fake**: mô hình giả (diarization theo năng lượng, ASR trả về độ dài đoạn). Chỉ để thử giao diện."

    with gr.Blocks(title="Cocktail-ASR demo") as demo:
        gr.Markdown(header)
        with gr.Row():
            with gr.Column(scale=2):
                audio = gr.Audio(sources=["upload", "microphone"], type="filepath", label="Âm thanh")
            with gr.Column(scale=1):
                n_spk = gr.Dropdown(spk_choices, value="Tự động", label="Số người nói")
                sep = gr.Checkbox(value=True, label="Tách giọng ở vùng nói chồng")
                diar = gr.Radio(diar_choices, value=models.default_diarizer, label="Mô hình phân đoạn (segmentation)")

        with gr.Tabs():
            with gr.Tab("Phiên âm"):
                run_btn = gr.Button("Phiên âm", variant="primary")
                summary = gr.Markdown()
                transcript = gr.HTML()
                plot = gr.Plot(label="Dòng thời gian")
                files = gr.File(label="Tải về (.txt, .srt)", file_count="multiple")
                gr.Markdown("### Giọng đã tách ở các vùng nói chồng đầu tiên")
                sep_note = gr.Markdown()
                players = []
                for _ in range(MAX_SEP_PLAYERS // 2):
                    with gr.Row():
                        players += [gr.Audio(visible=False, interactive=False) for _ in range(2)]
            with gr.Tab("So sánh pretrained / fine-tuned"):
                if not can_compare:
                    gr.Markdown("*Cần chạy với `--segmentation <ckpt>` để bật chế độ này.*")
                cmp_btn = gr.Button("Chạy cả hai", variant="primary", interactive=can_compare)
                with gr.Row():
                    with gr.Column():
                        gr.Markdown(f"### {BASE}")
                        a_sum, a_html, a_plot = gr.Markdown(), gr.HTML(), gr.Plot()
                    with gr.Column():
                        gr.Markdown(f"### {FINE}")
                        b_sum, b_html, b_plot = gr.Markdown(), gr.HTML(), gr.Plot()

        run_btn.click(on_run, [audio, diar, n_spk, sep], [summary, transcript, plot, files, sep_note, *players])
        cmp_btn.click(on_compare, [audio, n_spk, sep], [a_sum, a_html, a_plot, b_sum, b_html, b_plot])
    demo.queue(default_concurrency_limit=1)  # one GPU, shared models: process requests one at a time
    return demo


# ------------------------------------------------------------------ entry
def _demo_audio(path: Path) -> None:
    """A 12 s file with tone bursts separated by short pauses (for the self-test)."""
    from cocktail.data.audio import save_audio

    rng = np.random.default_rng(0)
    t = np.arange(int(1.6 * SR)) / SR
    parts = []
    for k in range(6):
        parts.append((0.3 * np.sin(2 * np.pi * (180 + 70 * k) * t) * np.hanning(len(t))).astype(np.float32))
        parts.append((0.001 * rng.standard_normal(int(0.4 * SR))).astype(np.float32))
    save_audio(path, np.concatenate(parts))


def selftest(models: Models, work_root: Path) -> None:
    wav = work_root / "selftest.wav"
    _demo_audio(wav)
    for diar in models.diarizers:
        for sep in (True, False):
            r = transcribe(models, str(wav), diar, None, sep, work_root)
            assert "Người 1" in r["html"] and Path(r["txt"]).read_text(encoding="utf-8").strip()
            assert Path(r["srt"]).exists() and r["plot"] is not None
            assert bool(r["players"]) == sep, r["players"]
            print("OK", r["summary"])
    build_ui(models, work_root)  # the Blocks graph must build without errors
    print("OK UI build")


def main(a) -> None:
    import os

    work_root = Path(a.work_dir or Path(tempfile.gettempdir()) / "cocktail_demo")
    work_root.mkdir(parents=True, exist_ok=True)
    models = Models(a)
    if a.selftest:
        selftest(models, work_root)
        return
    demo = build_ui(models, work_root)
    demo.launch(server_name=a.host, server_port=a.port, share=a.share, allowed_paths=[str(work_root)],
                inbrowser=a.inbrowser and not a.share and not os.environ.get("KAGGLE_KERNEL_RUN_TYPE"))
