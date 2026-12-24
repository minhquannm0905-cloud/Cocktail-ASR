"""Compare transcripts of the same recordings with and without the guards.

    python scripts/guard_report.py runs/real_noguard runs/real_guard > guard_report.md

For every file: transcribed segments, total words, segments that still look like
repetition loops (TextGuard.is_bad), the worst compression ratio, and turns removed
by the non-speech filter.  Prints a markdown table and the worst examples.
"""

import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from cocktail.pipeline.guard import TextGuard, compression_ratio  # noqa: E402


def stats(run: Path, uri: str) -> dict:
    segs = json.loads((run / "seglst" / f"{uri}.json").read_text(encoding="utf-8"))
    said = [s for s in segs if s["words"].strip()]
    g = TextGuard()
    bad = [s for s in said if g.is_bad(s["words"], s["end_time"] - s["start_time"])]
    ns = run / "nonspeech" / f"{uri}.json"
    return {
        "segments": len(said),
        "words": sum(len(s["words"].split()) for s in said),
        "loops": len(bad),
        "max_ratio": round(max((compression_ratio(s["words"]) for s in said), default=0), 2),
        "nonspeech": len(json.loads(ns.read_text(encoding="utf-8"))) if ns.exists() else 0,
        "speakers": len({s["speaker"] for s in said}),
        "bad_examples": [s["words"][:90] for s in bad[:3]],
    }


def main(a: str, b: str) -> None:
    ra, rb = Path(a), Path(b)
    uris = sorted(p.stem for p in (ra / "seglst").glob("*.json"))
    print(f"| file | run | speakers | segments | words | loops | max gzip ratio | non-speech turns dropped |")
    print("|---|---|---|---|---|---|---|---|")
    out = {}
    for u in uris:
        for name, r in ((ra.name, ra), (rb.name, rb)):
            s = stats(r, u)
            out[f"{u}/{name}"] = s
            print(f"| {u} | {name} | {s['speakers']} | {s['segments']} | {s['words']} | {s['loops']} | "
                  f"{s['max_ratio']} | {s['nonspeech']} |")
    print()
    for u in uris:
        print(f"### {u}: loops left in `{ra.name}`")
        for e in out[f"{u}/{ra.name}"]["bad_examples"]:
            print(f"- {e} ...")
        ns = rb / "nonspeech" / f"{u}.json"
        if ns.exists():
            d = json.loads(ns.read_text(encoding="utf-8"))
            tops: dict[str, int] = {}
            for x in d:
                tops[x["top"]] = tops.get(x["top"], 0) + 1
            print(f"- dropped by the non-speech filter in `{rb.name}`: {len(d)} turns, top AudioSet labels {tops}")
        print()
    (rb / "guard_report.json").write_text(json.dumps(out, ensure_ascii=False, indent=1), encoding="utf-8")


if __name__ == "__main__":
    main(sys.argv[1], sys.argv[2])
