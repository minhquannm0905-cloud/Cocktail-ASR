"""End-to-end: audio -> who spoke when -> (separate overlaps) -> what each person said.

Separation modes (the main ablation of the project)
---------------------------------------------------
none     ASR runs on the original mixture for every speaker turn.
overlap  Only regions where >= 2 speakers overlap are separated; the separated stream
         of each speaker replaces the mixture inside that speaker's turn (short
         crossfade at the edges). Single-speaker audio is never touched, so it does
         not pick up separation artifacts.
all      Every turn is passed through the separator, even when one person talks.
         Shows what happens when separation is applied blindly.

Outputs in <out>/:
    rttm/{uri}.rttm      hypothesis diarization
    seglst/{uri}.json    hypothesis transcript (speaker, start, end, words) for meeteval
    txt/{uri}.txt        readable transcript
    srt/{uri}.srt        subtitles
    sep/{uri}/...        separated windows + sep.json (if --save-sep), for SI-SDR eval
    run.json             settings, per-file timings and real-time factor
"""

from __future__ import annotations

import json
import time
from pathlib import Path

import numpy as np
from pyannote.core import Segment
from tqdm import tqdm

from cocktail import SAMPLE_RATE as SR
from cocktail.data.audio import load_audio, save_audio
from cocktail.pipeline.diarize import overlap_regions, speaker_turns, write_rttm
from cocktail.pipeline.separate import separate_region


def _fmt(t: float, srt: bool = False) -> str:
    h, rem = divmod(t, 3600)
    m, s = divmod(rem, 60)
    if srt:
        return f"{int(h):02d}:{int(m):02d}:{int(s):02d},{int(round((s % 1) * 1000)) % 1000:03d}"
    return f"{int(h):02d}:{int(m):02d}:{s:05.2f}" if h else f"{int(m):02d}:{s:05.2f}"


def _paste(x: np.ndarray, y: np.ndarray, at: int, fade: int) -> None:
    """Replace x[at:at+len(y)] by y with linear crossfades of `fade` samples."""
    at0, at1 = max(at, 0), min(at + len(y), len(x))
    if at1 <= at0:
        return
    y = y[at0 - at : at1 - at]
    w = np.ones(len(y), dtype=np.float32)
    f = min(fade, len(y) // 2)
    if f:
        ramp = np.linspace(0, 1, f, dtype=np.float32)
        w[:f], w[-f:] = ramp, ramp[::-1]
    x[at0:at1] = w * y + (1 - w) * x[at0:at1]


def _active(ann, region: Segment, k: int = 2) -> list[str]:
    """The k speakers talking the most inside `region`."""
    dur = {s: ann.label_timeline(s).crop(region).duration() for s in ann.labels()}
    return [s for s, d in sorted(dur.items(), key=lambda kv: -kv[1]) if d > 0][:k]


def process_file(audio_path, uri, diarizer, separator, asr, mode="overlap", out=Path("runs/run"),
                 context=1.0, fade=0.02, num_speakers=None, save_sep=False, min_turn=0.3,
                 nonspeech=None) -> dict:
    """`asr` may be a GuardedASR (repetition guard); `nonspeech` an optional
    NonSpeechFilter that removes laughter / music turns before ASR."""
    t0 = time.time()
    audio = load_audio(audio_path)
    ann = diarizer(str(audio_path), uri, num_speakers=num_speakers)
    t_diar = time.time() - t0
    write_rttm(ann, out / "rttm" / f"{uri}.rttm")

    # Whisper hallucinates whole sentences on near-empty clips, so very short turns
    # stay in the diarization output but are not sent to ASR
    turns = [t for t in speaker_turns(ann) if t[2] - t[1] >= min_turn]
    patches: dict[str, list[tuple[int, np.ndarray]]] = {s: [] for s in ann.labels()}
    sep_log = []

    def run_sep(region: Segment, spks: list[str]):
        streams, win, conf = separate_region(audio, region, spks, ann, separator, context)
        for s, y in streams.items():
            patches[s].append((int(region.start * SR), y))
            if save_sep:
                f = f"{len(sep_log):04d}_{s}.wav"
                save_audio(out / "sep" / uri / f, y)
                sep_log.append({"file": f, "speaker": s, "start": region.start, "end": region.end, "confidence": conf})

    t1 = time.time()
    if mode == "overlap" and separator is not None:
        for region in overlap_regions(ann):
            spks = _active(ann, region)
            if len(spks) >= 2:
                run_sep(region, spks)
    elif mode == "all" and separator is not None:
        for spk, st, en in turns:
            region = Segment(st, en)
            others = [s for s in _active(ann, Segment(max(0, st - context), en + context), k=3) if s != spk]
            run_sep(region, [spk] + others[:1])
    t_sep = time.time() - t1

    chunks = []
    for spk, st, en in turns:
        a, b = int(st * SR), int(en * SR)
        x = audio[a:b].copy()
        for at, y in patches[spk]:
            if at < b and at + len(y) > a:
                _paste(x, y, at - a, int(fade * SR))
        chunks.append(x)

    t2 = time.time()
    dropped_nonspeech = []
    if nonspeech is not None and chunks:
        decisions = nonspeech.decide(chunks)
        keep = [i for i, d in enumerate(decisions) if d.keep]
        dropped_nonspeech = [
            {"speaker": turns[i][0], "start": round(turns[i][1], 2), "end": round(turns[i][2], 2),
             "speech": round(d.speech, 3), "non_speech": round(d.non_speech, 3), "top": d.top}
            for i, d in enumerate(decisions) if not d.keep
        ]
    else:
        keep = list(range(len(chunks)))
    g0 = dict(getattr(asr, "stats", {}) or {})
    kept_texts = asr([chunks[i] for i in keep]) if keep else []
    texts = [""] * len(chunks)
    for i, t in zip(keep, kept_texts):
        texts[i] = t
    guard_delta = {k: v - g0.get(k, 0) for k, v in (getattr(asr, "stats", {}) or {}).items()}
    t_asr = time.time() - t2

    seglst = [
        {"session_id": uri, "speaker": spk, "start_time": round(st, 3), "end_time": round(en, 3), "words": txt}
        for (spk, st, en), txt in zip(turns, texts)
    ]
    for sub in ("seglst", "txt", "srt"):
        (out / sub).mkdir(parents=True, exist_ok=True)
    (out / "seglst" / f"{uri}.json").write_text(json.dumps(seglst, ensure_ascii=False, indent=1), encoding="utf-8")
    with open(out / "txt" / f"{uri}.txt", "w", encoding="utf-8") as fh:
        for s in seglst:
            if s["words"]:
                fh.write(f"[{_fmt(s['start_time'])} - {_fmt(s['end_time'])}] {s['speaker']}: {s['words']}\n")
    with open(out / "srt" / f"{uri}.srt", "w", encoding="utf-8") as fh:
        for i, s in enumerate((s for s in seglst if s["words"]), 1):
            fh.write(f"{i}\n{_fmt(s['start_time'], True)} --> {_fmt(s['end_time'], True)}\n[{s['speaker']}] {s['words']}\n\n")
    if save_sep and sep_log:
        (out / "sep" / uri / "sep.json").write_text(json.dumps(sep_log, indent=1), encoding="utf-8")
    if dropped_nonspeech:
        (out / "nonspeech").mkdir(parents=True, exist_ok=True)
        (out / "nonspeech" / f"{uri}.json").write_text(json.dumps(dropped_nonspeech, ensure_ascii=False, indent=1),
                                                     encoding="utf-8")

    try:
        import torch

        if torch.cuda.is_available():
            torch.cuda.empty_cache()
    except ImportError:
        pass

    dur = len(audio) / SR
    total = time.time() - t0
    return {
        "uri": uri,
        "duration": round(dur, 2),
        "speakers": len(ann.labels()),
        "turns": len(turns),
        "separated_regions": len({(e["start"], e["end"]) for e in sep_log}) if save_sep else None,
        "time": {"diarization": round(t_diar, 2), "separation": round(t_sep, 2), "asr": round(t_asr, 2), "total": round(total, 2)},
        "rtf": round(total / dur, 3) if dur else None,
        "guard": guard_delta or None,
        "nonspeech_dropped": len(dropped_nonspeech) if nonspeech is not None else None,
    }


def run(inputs: list[tuple[str, str, int | None]], out_dir, diarizer, separator, asr, mode, settings: dict, **kw) -> dict:
    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)
    results = []
    for path, uri, n_spk in tqdm(inputs, desc=f"run[{mode}]"):
        results.append(process_file(path, uri, diarizer, separator, asr, mode, out, num_speakers=n_spk, **kw))
    dur = sum(r["duration"] for r in results)
    tot = sum(r["time"]["total"] for r in results)
    summary = {"settings": settings, "files": len(results), "audio_hours": round(dur / 3600, 3),
               "rtf": round(tot / dur, 3) if dur else None, "results": results}
    (out / "run.json").write_text(json.dumps(summary, ensure_ascii=False, indent=1), encoding="utf-8")
    return summary
