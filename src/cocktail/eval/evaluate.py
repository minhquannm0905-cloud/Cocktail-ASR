"""Score a `cocktail run` output against ViMix references, grouped by overlap level.

Metrics
-------
DER          diarization error rate (pyannote.metrics), whole file
DER@overlap  DER restricted to reference regions where >= 2 people talk
cpWER        concatenated minimum-permutation WER (meeteval): who said what
ORC-WER      speaker-agnostic WER (meeteval): what was said, ignoring who
SI-SDRi      separation quality on separated windows (needs --save-sources at
             simulation and --save-sep at run time)

Every metric is reported for all files and for buckets of the *reference*
overlap ratio, so you can see where each component starts to break.
"""

from __future__ import annotations

import json
import re
import unicodedata
from pathlib import Path

import numpy as np
from pyannote.core import Annotation, Segment, Timeline

from cocktail import SAMPLE_RATE as SR
from cocktail.data.audio import load_audio
from cocktail.pipeline.diarize import load_rttm

_PUNCT = re.compile(r"[^\w\s]", re.UNICODE)


def normalize(text: str) -> str:
    text = unicodedata.normalize("NFC", text).lower()
    return " ".join(_PUNCT.sub(" ", text).replace("_", " ").split())


def si_sdr(est: np.ndarray, ref: np.ndarray) -> float:
    n = min(len(est), len(ref))
    est, ref = est[:n] - est[:n].mean(), ref[:n] - ref[:n].mean()
    alpha = np.dot(est, ref) / (np.dot(ref, ref) + 1e-12)
    target = alpha * ref
    noise = est - target
    return float(10 * np.log10((np.sum(target**2) + 1e-12) / (np.sum(noise**2) + 1e-12)))


def _edits(a: list[str], b: list[str]) -> int:
    prev = list(range(len(b) + 1))
    for i, x in enumerate(a, 1):
        cur = [i] + [0] * len(b)
        for j, y in enumerate(b, 1):
            cur[j] = min(prev[j] + 1, cur[j - 1] + 1, prev[j - 1] + (x != y))
        prev = cur
    return prev[-1]


def _cpwer_fallback(ref: list[dict], hyp: list[dict]) -> tuple[int, int]:
    """cpWER without meeteval (Windows): best speaker mapping, per-speaker concatenation."""
    from itertools import permutations

    def by_spk(segs):
        out: dict[str, list[str]] = {}
        for s in sorted(segs, key=lambda s: s["start_time"]):
            out.setdefault(s["speaker"], []).extend(s["words"].split())
        return out

    r, h = by_spk(ref), by_spk(hyp)
    rk, hk = list(r), list(h)
    n = max(len(rk), len(hk))
    rk += [None] * (n - len(rk))
    hk += [None] * (n - len(hk))
    length = sum(len(v) for v in r.values())
    best = min(
        sum(_edits(r.get(a, []), h.get(b, [])) for a, b in zip(rk, perm)) for perm in permutations(hk)
    )
    return best, length


def _seglst(path: Path) -> list[dict]:
    items = json.loads(path.read_text(encoding="utf-8")) if path.exists() else []
    return [dict(it, words=normalize(it.get("words", ""))) for it in items]


def _bucket(ratio: float, edges: list[float]) -> str:
    for lo, hi in zip(edges[:-1], edges[1:]):
        if lo <= ratio < hi or (hi == edges[-1] and ratio == hi):
            return f"{lo:.0%}-{hi:.0%}"
    return "other"


class _Acc:
    """Accumulates error counts so rates are corpus-level, not averages of per-file rates."""

    def __init__(self):
        self.files = 0
        self.hours = 0.0
        self.der = np.zeros(2)  # errors, total
        self.der_ov = np.zeros(2)
        self.cp = np.zeros(2)
        self.orc = np.zeros(2)
        self.sisdri: list[float] = []

    def row(self) -> dict:
        rate = lambda a: round(100 * a[0] / a[1], 2) if a[1] else None  # noqa: E731
        return {
            "files": self.files,
            "hours": round(self.hours, 2),
            "DER": rate(self.der),
            "DER@overlap": rate(self.der_ov),
            "cpWER": rate(self.cp),
            "ORC-WER": rate(self.orc),
            "SI-SDRi": round(float(np.mean(self.sisdri)), 2) if self.sisdri else None,
        }


def evaluate(data_dir, split: str, hyp_dir, collar: float = 0.25, edges: list[float] | None = None) -> dict:
    try:
        from meeteval.wer import api as mw
    except ImportError:  # Windows: cpWER via fallback, ORC-WER unavailable
        mw = None
    from pyannote.metrics.diarization import DiarizationErrorRate

    data, hyp = Path(data_dir), Path(hyp_dir)
    edges = edges or [0.0, 0.05, 0.15, 0.3, 1.0]
    metas = [json.loads(line) for line in (data / "meta" / f"{split}.jsonl").read_text().splitlines() if line.strip()]
    metas = [m for m in metas if (hyp / "rttm" / f"{m['uri']}.rttm").exists()]
    if not metas:
        raise SystemExit(f"No hypothesis found in {hyp}/rttm for split '{split}'. Run `cocktail run` first.")

    der_metric = DiarizationErrorRate(collar=collar, skip_overlap=False)
    der_ov_metric = DiarizationErrorRate(collar=0.0, skip_overlap=False)
    groups: dict[str, _Acc] = {"all": _Acc()}
    per_file = []

    for m in metas:
        uri = m["uri"]
        ref: Annotation = load_rttm(data / "rttm" / f"{uri}.rttm", uri)
        hyp_ann: Annotation = load_rttm(hyp / "rttm" / f"{uri}.rttm", uri)
        uem = Timeline([Segment(0, m["duration"])])

        d = der_metric(ref, hyp_ann, uem=uem, detailed=True)
        der = (d["confusion"] + d["missed detection"] + d["false alarm"], d["total"])
        ov = ref.get_overlap().support()
        if ov.duration() > 0:
            d2 = der_ov_metric(ref, hyp_ann, uem=ov, detailed=True)
            der_ov = (d2["confusion"] + d2["missed detection"] + d2["false alarm"], d2["total"])
        else:
            der_ov = (0.0, 0.0)

        r_seg, h_seg = _seglst(data / "seglst" / f"{uri}.json"), _seglst(hyp / "seglst" / f"{uri}.json")
        cp = orc = (0, 0)
        if any(s["words"] for s in r_seg):
            h_seg = h_seg or [{"session_id": uri, "speaker": "none", "start_time": 0, "end_time": 0, "words": ""}]
            if mw is not None:
                c, o = mw.cpwer(r_seg, h_seg)[uri], mw.orcwer(r_seg, h_seg)[uri]
                cp, orc = (c.errors, c.length), (o.errors, o.length)
            else:
                cp = _cpwer_fallback(r_seg, h_seg)

        sisdri = []
        sep_json = hyp / "sep" / uri / "sep.json"
        src_dir = data / "sources" / uri
        if sep_json.exists() and src_dir.exists():
            mapping = der_metric.optimal_mapping(ref, hyp_ann)  # hyp label -> ref label
            mix = load_audio(data / "wav" / f"{uri}.wav")
            sources = {p.stem: load_audio(p) for p in src_dir.glob("*.wav")}
            for e in json.loads(sep_json.read_text()):
                ref_spk = mapping.get(e["speaker"])
                if ref_spk not in sources:
                    continue
                a, b = int(e["start"] * SR), int(e["end"] * SR)
                est = load_audio(hyp / "sep" / uri / e["file"])
                tgt = sources[ref_spk][a:b]
                if len(tgt) < SR // 10 or np.std(tgt) < 1e-5:
                    continue
                sisdri.append(si_sdr(est, tgt) - si_sdr(mix[a:b], tgt))

        for key in ("all", _bucket(m["overlap_ratio"], edges)):
            g = groups.setdefault(key, _Acc())
            g.files += 1
            g.hours += m["duration"] / 3600
            g.der += der
            g.der_ov += der_ov
            g.cp += cp
            g.orc += orc
            g.sisdri += sisdri

        per_file.append(
            {
                "uri": uri,
                "overlap_ratio": m["overlap_ratio"],
                "DER": round(100 * der[0] / der[1], 2) if der[1] else None,
                "cpWER": round(100 * cp[0] / cp[1], 2) if cp[1] else None,
                "SI-SDRi": round(float(np.mean(sisdri)), 2) if sisdri else None,
            }
        )

    order = ["all"] + [_bucket((lo + hi) / 2, edges) for lo, hi in zip(edges[:-1], edges[1:])]
    table = {k: groups[k].row() for k in order if k in groups}
    report = {"split": split, "hyp": str(hyp), "collar": collar, "by_overlap": table, "per_file": per_file}
    if (hyp / "run.json").exists():
        report["rtf"] = json.loads((hyp / "run.json").read_text()).get("rtf")
        report["settings"] = json.loads((hyp / "run.json").read_text()).get("settings")

    (hyp / "eval.json").write_text(json.dumps(report, ensure_ascii=False, indent=1), encoding="utf-8")
    (hyp / "eval.md").write_text(to_markdown(report), encoding="utf-8")
    return report


def to_markdown(report: dict) -> str:
    cols = ["files", "hours", "DER", "DER@overlap", "cpWER", "ORC-WER", "SI-SDRi"]
    lines = [
        f"Split `{report['split']}`, hypothesis `{report['hyp']}`, DER collar {report['collar']} s"
        + (f", RTF {report['rtf']}" if report.get("rtf") is not None else ""),
        "",
        "| overlap | " + " | ".join(cols) + " |",
        "|---" * (len(cols) + 1) + "|",
    ]
    for k, row in report["by_overlap"].items():
        lines.append(f"| {k} | " + " | ".join("–" if row[c] is None else str(row[c]) for c in cols) + " |")
    return "\n".join(lines) + "\n\nDER/cpWER/ORC-WER in %, SI-SDRi in dB.\n"


def compare(eval_files: list[str]) -> str:
    """One table, one row per run (overall numbers): the ablation table for the report."""
    cols = ["DER", "DER@overlap", "cpWER", "ORC-WER", "SI-SDRi"]
    lines = ["| run | " + " | ".join(cols) + " | RTF |", "|---" * (len(cols) + 2) + "|"]
    for f in eval_files:
        r = json.loads(Path(f).read_text(encoding="utf-8"))
        row = r["by_overlap"]["all"]
        name = Path(r["hyp"]).name
        lines.append(f"| {name} | " + " | ".join("–" if row[c] is None else str(row[c]) for c in cols) + f" | {r.get('rtf', '–')} |")
    return "\n".join(lines) + "\n"
