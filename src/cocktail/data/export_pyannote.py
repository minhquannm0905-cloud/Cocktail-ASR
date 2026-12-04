"""Turn a ViMix folder into a pyannote.database protocol.

Writes, next to the data:
    <out>/pyannote/database.yml
    <out>/pyannote/lists/{train,development,test}.lst
    <out>/pyannote/rttm/{...}.rttm      (concatenated per split)
    <out>/pyannote/uem/{...}.uem        (whole file is annotated)

Audio paths in database.yml are relative to the yml file, so the whole ViMix folder
can be zipped, uploaded as a Kaggle Dataset and used from /kaggle/input unchanged.
Protocol name: <name>.SpeakerDiarization.<subset>   (default ViMix.SpeakerDiarization.default)
"""

from __future__ import annotations

import json
from pathlib import Path

import soundfile as sf

PYANNOTE_SPLIT = {"train": "train", "dev": "development", "test": "test"}


def export_pyannote(data_dir: str | Path, name: str = "ViMix", subset: str = "default") -> Path:
    data = Path(data_dir).resolve()
    out = data / "pyannote"
    for sub in ("lists", "rttm", "uem"):
        (out / sub).mkdir(parents=True, exist_ok=True)

    protocol: dict[str, dict[str, str]] = {}
    for split, pa_split in PYANNOTE_SPLIT.items():
        meta_file = data / "meta" / f"{split}.jsonl"
        if not meta_file.exists() or meta_file.stat().st_size == 0:
            continue
        metas = [json.loads(line) for line in meta_file.read_text().splitlines() if line.strip()]
        uris = [m["uri"] for m in metas]

        (out / "lists" / f"{pa_split}.lst").write_text("\n".join(uris) + "\n")
        with open(out / "uem" / f"{pa_split}.uem", "w") as fh:
            for m in metas:
                info = sf.info(str(data / "wav" / f"{m['uri']}.wav"))
                real = int(info.frames / info.samplerate * 1000) / 1000 - 0.001  # never past the end
                fh.write(f"{m['uri']} 1 0.000 {min(m['duration'], real):.3f}\n")
        with open(out / "rttm" / f"{pa_split}.rttm", "w", encoding="utf-8") as fh:
            for uri in uris:
                fh.write((data / "rttm" / f"{uri}.rttm").read_text(encoding="utf-8"))
        protocol[pa_split] = {
            "uri": f"lists/{pa_split}.lst",
            "annotation": f"rttm/{pa_split}.rttm",
            "annotated": f"uem/{pa_split}.uem",
        }

    if not protocol:
        raise SystemExit(f"No meta/*.jsonl found in {data}. Run `cocktail simulate` first.")

    lines = ["Databases:", f"  {name}: ../wav/{{uri}}.wav", "", "Protocols:", f"  {name}:", "    SpeakerDiarization:"]
    lines += [f"      {subset}:", "        scope: file"]
    for pa_split, files in protocol.items():
        lines.append(f"        {pa_split}:")
        lines += [f"          {k}: {v}" for k, v in files.items()]
    yml = out / "database.yml"
    yml.write_text("\n".join(lines) + "\n")
    return yml
