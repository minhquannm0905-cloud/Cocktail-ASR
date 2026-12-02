"""Build a JSONL manifest of single-speaker utterances from a source corpus.

One line per utterance:
    {"id": ..., "audio": "/abs/path.wav", "speaker": ..., "text": ..., "duration": 3.21}

Supported layouts
-----------------
vivos   VIVOS release: <root>/{train,test}/prompts.txt + waves/<SPK>/<ID>.wav
folder  Any corpus laid out as <root>/<speaker>/**/*.{wav,flac,mp3}; a transcript is
        read from a sibling .txt with the same stem when present.
tsv     A tab-separated file with columns: audio<TAB>speaker<TAB>text (header optional).
        Relative audio paths are resolved against the TSV's folder.
"""

from __future__ import annotations

import csv
import json
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

from tqdm import tqdm

from cocktail.data.audio import audio_duration

AUDIO_EXT = {".wav", ".flac", ".mp3", ".ogg", ".m4a"}


def _vivos(root: Path) -> list[dict]:
    items = []
    for split in ("train", "test"):
        prompts = root / split / "prompts.txt"
        if not prompts.exists():
            continue
        for line in prompts.read_text(encoding="utf-8").splitlines():
            if not line.strip():
                continue
            uid, _, text = line.partition(" ")
            spk = uid.split("_")[0]
            wav = root / split / "waves" / spk / f"{uid}.wav"
            if wav.exists():
                items.append({"id": uid, "audio": str(wav.resolve()), "speaker": spk, "text": text.strip()})
    if not items:
        raise SystemExit(f"No VIVOS utterances found under {root} (expected train/prompts.txt).")
    return items


def _folder(root: Path) -> list[dict]:
    items = []
    for spk_dir in sorted(p for p in root.iterdir() if p.is_dir()):
        for f in sorted(spk_dir.rglob("*")):
            if f.suffix.lower() not in AUDIO_EXT:
                continue
            txt = f.with_suffix(".txt")
            text = txt.read_text(encoding="utf-8").strip() if txt.exists() else ""
            items.append(
                {"id": f"{spk_dir.name}_{f.stem}", "audio": str(f.resolve()), "speaker": spk_dir.name, "text": text}
            )
    if not items:
        raise SystemExit(f"No audio found in speaker sub-folders of {root}.")
    return items


def _tsv(path: Path) -> list[dict]:
    items = []
    with path.open(encoding="utf-8") as fh:
        for i, row in enumerate(csv.reader(fh, delimiter="\t")):
            if not row or (i == 0 and row[0].lower() in {"audio", "path", "file"}):
                continue
            audio = Path(row[0])
            if not audio.is_absolute():
                audio = path.parent / audio
            items.append(
                {
                    "id": f"{row[1]}_{audio.stem}",
                    "audio": str(audio.resolve()),
                    "speaker": row[1],
                    "text": row[2] if len(row) > 2 else "",
                }
            )
    return items


def build_manifest(
    fmt: str,
    source: str | Path,
    out: str | Path,
    min_duration: float = 1.0,
    max_duration: float = 20.0,
    workers: int = 8,
) -> dict:
    source = Path(source)
    readers = {"vivos": _vivos, "folder": _folder, "tsv": _tsv}
    items = readers[fmt](source)

    with ThreadPoolExecutor(workers) as ex:
        durs = list(tqdm(ex.map(lambda it: audio_duration(it["audio"]), items), total=len(items), desc="durations"))

    kept = []
    for it, d in zip(items, durs):
        if min_duration <= d <= max_duration:
            it["duration"] = round(d, 3)
            kept.append(it)

    out = Path(out)
    out.parent.mkdir(parents=True, exist_ok=True)
    with out.open("w", encoding="utf-8") as fh:
        for it in kept:
            fh.write(json.dumps(it, ensure_ascii=False) + "\n")

    speakers = {it["speaker"] for it in kept}
    return {
        "utterances": len(kept),
        "dropped": len(items) - len(kept),
        "speakers": len(speakers),
        "hours": round(sum(it["duration"] for it in kept) / 3600, 2),
    }


def read_manifest(path: str | Path) -> list[dict]:
    with open(path, encoding="utf-8") as fh:
        return [json.loads(line) for line in fh if line.strip()]
