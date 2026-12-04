"""Speech separation on short windows, with diarization-guided stream assignment.

A separation model turns a 2-speaker window into 2 streams but does not say which
stream is which speaker. We solve that with the diarization itself: the window is
padded with `context` seconds on each side, and those padded parts usually contain
only one of the two speakers. The stream with more energy where speaker A talks
alone belongs to A (permutation chosen to maximize the total energy match).

Backends
--------
sepformer  SpeechBrain SepFormer (default checkpoint speechbrain/sepformer-whamr16k,
           16 kHz, trained on noisy + reverberant mixtures)
identity   No-op that returns the mixture for every speaker (testing / ablation)
"""

from __future__ import annotations

from itertools import permutations

import numpy as np
from pyannote.core import Annotation, Segment

from cocktail import SAMPLE_RATE as SR


class SepformerSeparator:
    num_streams = 2

    def __init__(self, source: str = "speechbrain/sepformer-whamr16k", device: str | None = None, savedir: str | None = None):
        import torch
        from speechbrain.inference.separation import SepformerSeparation

        device = device or ("cuda:0" if torch.cuda.is_available() else "cpu")  # speechbrain wants "cuda:N"
        self.torch = torch
        self.model = SepformerSeparation.from_hparams(
            source=source, savedir=savedir or f"pretrained_models/{source.split('/')[-1]}", run_opts={"device": device}
        )
        self.device = device

    def __call__(self, x: np.ndarray) -> np.ndarray:
        """(T,) -> (num_streams, T)"""
        with self.torch.no_grad():
            est = self.model.separate_batch(self.torch.from_numpy(x).float().unsqueeze(0).to(self.device))
        y = est[0].T.cpu().numpy()[:, : len(x)]
        if y.shape[1] < len(x):
            y = np.pad(y, ((0, 0), (0, len(x) - y.shape[1])))
        # SepFormer output scale is arbitrary: match each stream to the mixture level
        return np.stack([s * (np.std(x) / (np.std(s) + 1e-8)) for s in y]).astype(np.float32)


class IdentitySeparator:
    num_streams = 2

    def __call__(self, x: np.ndarray) -> np.ndarray:
        return np.stack([x, x])


def build_separator(name: str, model: str | None = None, device: str | None = None):
    if name == "sepformer":
        return SepformerSeparator(model or "speechbrain/sepformer-whamr16k", device)
    if name == "identity":
        return IdentitySeparator()
    raise ValueError(f"unknown separator {name!r}")


def _mask(ann: Annotation, spk: str, others: list[str], win: Segment, n: int) -> np.ndarray:
    """Boolean mask (n samples) of where `spk` talks alone inside `win`."""
    m = np.zeros(n, dtype=bool)
    for seg in ann.label_timeline(spk).crop(win):
        m[int((seg.start - win.start) * SR) : int((seg.end - win.start) * SR)] = True
    for o in others:
        for seg in ann.label_timeline(o).crop(win):
            m[int((seg.start - win.start) * SR) : int((seg.end - win.start) * SR)] = False
    return m


def separate_region(
    audio: np.ndarray,
    region: Segment,
    speakers: list[str],
    ann: Annotation,
    separator,
    context: float = 1.0,
) -> tuple[dict[str, np.ndarray], Segment, float]:
    """Separate `region` and return {speaker: stream cropped to region}, the padded window and a confidence.

    Confidence is the share of solo-context energy explained by the chosen assignment
    (0.5 = no better than chance, 1.0 = perfectly consistent).
    """
    total = len(audio) / SR
    win = Segment(max(0.0, region.start - context), min(total, region.end + context))
    a, b = int(win.start * SR), int(win.end * SR)
    x = audio[a:b]
    streams = separator(x)

    spks = speakers[: streams.shape[0]]
    masks = {s: _mask(ann, s, [o for o in spks if o != s], win, len(x)) for s in spks}
    energy = np.array([[float(np.sum(st[masks[s]] ** 2)) for s in spks] for st in streams])  # (streams, spks)

    best, best_score = None, -1.0
    for perm in permutations(range(streams.shape[0]), len(spks)):
        score = sum(energy[perm[j], j] for j in range(len(spks)))
        if score > best_score:
            best, best_score = perm, score
    conf = best_score / (energy.sum() + 1e-12) if energy.sum() > 0 else 0.5

    r0, r1 = int((region.start - win.start) * SR), int((region.end - win.start) * SR)
    return {s: streams[best[j], r0:r1] for j, s in enumerate(spks)}, win, float(conf)
