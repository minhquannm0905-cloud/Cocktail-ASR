"""Check stream assignment + SI-SDRi with a separator that returns the true sources (shuffled)."""
import json, random
from pathlib import Path
import numpy as np
import cocktail.pipeline.run as R
from cocktail import SAMPLE_RATE as SR
from cocktail.data.audio import load_audio
from cocktail.pipeline.diarize import OracleDiarizer
from cocktail.pipeline.asr import DummyASR
from cocktail.eval.evaluate import evaluate

DATA = Path("/tmp/vimix_test/data"); state = {}
orig = R.separate_region
def wrapped(audio, region, spks, ann, sep, context=1.0):
    total = len(audio) / SR
    state["a"] = int(max(0.0, region.start - context) * SR)
    return orig(audio, region, spks, ann, sep, context)
R.separate_region = wrapped

class OracleSep:
    num_streams = 2
    def __call__(self, x):
        srcs = state["srcs"]; a = state["a"]
        spks = list(srcs); random.shuffle(spks)
        out = [srcs[s][a:a+len(x)] for s in spks[:2]]
        out = [np.pad(o, (0, len(x)-len(o))) for o in out]
        return np.stack(out)

metas = [json.loads(l) for l in (DATA/"meta/test.jsonl").read_text().splitlines()]
out = Path("/tmp/vimix_test/runs/oracle_sep")
for m in metas:
    state["srcs"] = {p.stem: load_audio(p) for p in (DATA/"sources"/m["uri"]).glob("*.wav")}
    R.process_file(str(DATA/"wav"/f"{m['uri']}.wav"), m["uri"], OracleDiarizer(str(DATA)), OracleSep(), DummyASR(), "overlap", out, save_sep=True)
confs = [e["confidence"] for f in out.glob("sep/*/sep.json") for e in json.loads(f.read_text())]
print("assignment confidence: min %.2f mean %.2f n=%d" % (min(confs), np.mean(confs), len(confs)))
print(evaluate(DATA, "test", out)["by_overlap"]["all"])
