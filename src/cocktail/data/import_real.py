"""Turn real recordings + corrected subtitles into a ViMix-style test set.

Workflow (CP6):
  1. `cocktail run --audio rec1.m4a rec2.m4a ...` produces draft subtitles (srt/).
  2. Correct each .srt in Subtitle Edit: times, speaker tag, words. Overlapping speech
     = two subtitle lines whose times overlap.
  3. `cocktail import-real --audio-dir <wav+srt folder> --out data/real_test`

Speaker tags accepted at the start of each subtitle: "[Quan] text" or "Quan: text".
Lines without a tag inherit the previous subtitle's speaker (and are reported).

Output layout matches `cocktail simulate`, with every file in the `test` split:
  wav/{uri}.wav (16 kHz mono), rttm/{uri}.rttm, seglst/{uri}.json, meta/test.jsonl
so `cocktail run --data <out> --split test` and `cocktail eval` work unchanged.
"""

from __future__ import annotations

import json
import re
from pathlib import Path

from cocktail import SAMPLE_RATE as SR
from cocktail.data.audio import load_audio, save_audio
from cocktail.data.simulate import _clean_label, _overlap_stats

AUDIO_EXT = {".wav", ".flac", ".mp3", ".m4a", ".aac", ".ogg", ".mp4", ".opus", ".wma"}
_TIME = re.compile(r"(\d+):(\d+):(\d+)[,.](\d+)\s*-->\s*(\d+):(\d+):(\d+)[,.](\d+)")
_TAG_BRACKET = re.compile(r"^\s*\[([^\]]{1,40})\]\s*(.*)$", re.S)
_TAG_COLON = re.compile(r"^\s*([^\s:][^:]{0,29}):\s+(.*)$", re.S)
_HTML = re.compile(r"<[^>]+>|\{\\[^}]*\}")


def _sec(h, m, s, ms) -> float:
    return int(h) * 3600 + int(m) * 60 + int(s) + int(ms.ljust(3, "0")[:3]) / 1000


def parse_srt(path: Path) -> tuple[list[dict], int]:
    """Return ([{start, end, speaker, words}], number of lines without a speaker tag)."""
    text = path.read_text(encoding="utf-8-sig").replace("\r\n", "\n")
    items, untagged, last_spk = [], 0, None
    for block in re.split(r"\n\s*\n", text.strip()):
        lines = [ln for ln in block.split("\n") if ln.strip()]
        idx = next((i for i, ln in enumerate(lines) if _TIME.search(ln)), None)
        if idx is None:
            continue
        g = _TIME.search(lines[idx]).groups()
        start, end = _sec(*g[:4]), _sec(*g[4:])
        body = _HTML.sub("", " ".join(lines[idx + 1 :])).strip()
        m = _TAG_BRACKET.match(body) or _TAG_COLON.match(body)
        if m:
            spk, words = m.group(1).strip(), m.group(2).strip()
        else:
            spk, words = last_spk or "unknown", body
            untagged += 1
        last_spk = spk
        if end > start:
            items.append({"start": start, "end": end, "speaker": _clean_label(spk), "words": words})
    return sorted(items, key=lambda x: x["start"]), untagged


def import_real(audio_dir: str | Path, out_dir: str | Path, srt_dir: str | Path | None = None,
                prefix: str = "real") -> dict:
    audio_dir, out = Path(audio_dir), Path(out_dir)
    srt_dir = Path(srt_dir) if srt_dir else audio_dir
    for sub in ("wav", "rttm", "seglst", "meta"):
        (out / sub).mkdir(parents=True, exist_ok=True)

    audios = sorted(p for p in audio_dir.iterdir() if p.suffix.lower() in AUDIO_EXT)
    metas, problems, speakers = [], [], set()
    for a in audios:
        srt = srt_dir / f"{a.stem}.srt"
        if not srt.exists():
            problems.append(f"{a.name}: no {srt.name}, skipped")
            continue
        segs, untagged = parse_srt(srt)
        if not segs:
            problems.append(f"{srt.name}: no subtitles found, skipped")
            continue
        if untagged:
            problems.append(f"{srt.name}: {untagged} line(s) without [speaker] tag, used previous speaker")

        speakers |= {s["speaker"] for s in segs}
        uri = f"{prefix}_{_clean_label(a.stem)}"
        x = load_audio(a)
        total = len(x) / SR
        late = [s for s in segs if s["end"] > total + 0.5]
        if late:
            problems.append(f"{srt.name}: {len(late)} subtitle(s) end after the audio ({total:.1f} s)")
        save_audio(out / "wav" / f"{uri}.wav", x)

        with open(out / "rttm" / f"{uri}.rttm", "w", encoding="utf-8") as fh:
            for s in segs:
                fh.write(f"SPEAKER {uri} 1 {s['start']:.3f} {s['end'] - s['start']:.3f} <NA> <NA> {s['speaker']} <NA> <NA>\n")
        seglst = [
            {"session_id": uri, "speaker": s["speaker"], "start_time": round(s["start"], 3),
             "end_time": round(s["end"], 3), "words": s["words"]}
            for s in segs
        ]
        (out / "seglst" / f"{uri}.json").write_text(json.dumps(seglst, ensure_ascii=False, indent=1), encoding="utf-8")

        speech, overlap = _overlap_stats([(s["speaker"], s["start"], s["end"]) for s in segs], total)
        metas.append({
            "uri": uri, "split": "test", "source": a.name, "duration": round(total, 2),
            "num_speakers": len({s["speaker"] for s in segs}), "num_turns": len(segs),
            "speech": round(speech, 2), "overlap": round(overlap, 2),
            "overlap_ratio": round(overlap / speech, 4) if speech else 0.0, "snr": None, "reverb": None,
        })

    with open(out / "meta" / "test.jsonl", "w", encoding="utf-8") as fh:
        for m in metas:
            fh.write(json.dumps(m, ensure_ascii=False) + "\n")
    return {
        "files": len(metas),
        "minutes": round(sum(m["duration"] for m in metas) / 60, 1),
        "speakers": sorted(speakers),
        "overlap_ratio_mean": round(sum(m["overlap_ratio"] for m in metas) / len(metas), 3) if metas else None,
        "warnings": problems,
    }
