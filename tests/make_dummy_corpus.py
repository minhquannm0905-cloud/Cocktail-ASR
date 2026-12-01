"""Create a tiny fake single-speaker corpus for smoke tests (no real speech needed).

Each "speaker" is a harmonic tone with its own pitch; each "utterance" is a few
voiced bursts separated by silence, so the energy VAD has something to find.

    python tests/make_dummy_corpus.py /tmp/dummy_corpus --speakers 12 --utts 6
"""

import argparse
from pathlib import Path

import numpy as np
import soundfile as sf

SR = 16000


def utterance(f0: float, rng: np.random.Generator) -> np.ndarray:
    parts = [np.zeros(int(rng.uniform(0.2, 0.5) * SR))]
    for _ in range(rng.integers(2, 5)):
        n = int(rng.uniform(0.4, 1.2) * SR)
        t = np.arange(n) / SR
        pitch = f0 * (1 + 0.05 * np.sin(2 * np.pi * rng.uniform(1, 4) * t))
        phase = 2 * np.pi * np.cumsum(pitch) / SR
        x = sum(np.sin(k * phase) / k for k in range(1, 6)) * np.hanning(n)
        parts += [0.3 * x, np.zeros(int(rng.uniform(0.15, 0.6) * SR))]
    return np.concatenate(parts).astype(np.float32)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("out")
    ap.add_argument("--speakers", type=int, default=12)
    ap.add_argument("--utts", type=int, default=6)
    a = ap.parse_args()
    rng = np.random.default_rng(0)
    for s in range(a.speakers):
        f0 = rng.uniform(90, 260)
        d = Path(a.out) / f"spk{s:02d}"
        d.mkdir(parents=True, exist_ok=True)
        for u in range(a.utts):
            sf.write(d / f"u{u:02d}.wav", utterance(f0, rng), SR)
            (d / f"u{u:02d}.txt").write_text(f"câu thử nghiệm {u} của người nói {s}", encoding="utf-8")
    print(f"wrote {a.speakers * a.utts} files to {a.out}")


if __name__ == "__main__":
    main()
