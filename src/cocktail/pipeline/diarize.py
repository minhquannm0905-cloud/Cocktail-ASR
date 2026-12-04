"""Who spoke when.

Backends
--------
pyannote  Pretrained pyannote pipeline (default: speaker-diarization-community-1).
          `segmentation` can point to a fine-tuned checkpoint from `cocktail train-seg`:
          only the segmentation model is swapped, embeddings, clustering and the tuned
          hyper-parameters stay as in the pretrained pipeline.
oracle    Read the reference RTTM (ViMix only). Removes diarization errors, so the
          remaining WER is due to separation + ASR alone. Useful for ablations.

The diarization output keeps overlapping turns; overlap regions (>= 2 active
speakers) are what the separation step works on.
"""

from __future__ import annotations

import os
from pathlib import Path

from pyannote.core import Annotation, Segment, Timeline


class PyannoteDiarizer:
    def __init__(
        self,
        pipeline: str = "pyannote/speaker-diarization-community-1",
        segmentation: str | None = None,
        device: str | None = None,
        token: str | None = None,
        pipeline_obj=None,
    ):
        import torch
        from pyannote.audio import Model, Pipeline
        from pyannote.audio.core.inference import Inference

        token = token or os.environ.get("HF_TOKEN")
        self.pipeline = pipeline_obj or Pipeline.from_pretrained(pipeline, token=token)
        if self.pipeline is None:
            raise SystemExit(f"Could not load '{pipeline}'. Accept its conditions on huggingface.co and set HF_TOKEN.")

        if segmentation:
            model = Model.from_pretrained(segmentation, token=token)
            old = self.pipeline._segmentation
            old_specs, new_specs = old.model.specifications, model.specifications
            if (new_specs.powerset, len(new_specs.classes)) != (old_specs.powerset, len(old_specs.classes)):
                raise SystemExit("Fine-tuned segmentation must keep the pretrained powerset setup (3 spk / 2 per frame).")
            self.pipeline._segmentation = Inference(
                model, duration=old.duration, step=old.step, skip_aggregation=True, batch_size=old.batch_size
            )

        device = device or ("cuda" if torch.cuda.is_available() else "cpu")
        self.pipeline.to(torch.device(device))

    def __call__(self, audio_path: str, uri: str, num_speakers: int | None = None, **_) -> Annotation:
        import torch

        from cocktail.data.audio import load_audio

        # decode ourselves (soundfile, ffmpeg for m4a/mp3) and pass the waveform in memory,
        # so pyannote does not depend on torchcodec/FFmpeg being usable on this machine
        wav = torch.from_numpy(load_audio(audio_path)).unsqueeze(0)
        out = self.pipeline({"uri": uri, "waveform": wav, "sample_rate": 16000}, num_speakers=num_speakers)
        ann = getattr(out, "speaker_diarization", out)  # pyannote 4 returns DiarizeOutput
        ann.uri = uri
        return ann


class OracleDiarizer:
    def __init__(self, data_dir: str):
        self.rttm_dir = Path(data_dir) / "rttm"

    def __call__(self, audio_path: str, uri: str, **_) -> Annotation:
        return load_rttm(self.rttm_dir / f"{uri}.rttm", uri)


def load_rttm(path: str | Path, uri: str | None = None) -> Annotation:
    ann = Annotation(uri=uri)
    for i, line in enumerate(Path(path).read_text(encoding="utf-8").splitlines()):
        f = line.split()
        if len(f) < 8 or f[0] != "SPEAKER":
            continue
        start, dur = float(f[3]), float(f[4])
        ann[Segment(start, start + dur), i] = f[7]
        ann.uri = ann.uri or f[1]
    return ann


def write_rttm(ann: Annotation, path: str | Path) -> None:
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w", encoding="utf-8") as fh:
        for seg, _, spk in ann.itertracks(yield_label=True):
            fh.write(f"SPEAKER {ann.uri} 1 {seg.start:.3f} {seg.duration:.3f} <NA> <NA> {spk} <NA> <NA>\n")


def overlap_regions(ann: Annotation, min_duration: float = 0.2) -> Timeline:
    """Regions where at least two speakers are active."""
    return Timeline([s for s in ann.get_overlap() if s.duration >= min_duration]).support()


def speaker_turns(ann: Annotation, merge_gap: float = 0.5, max_len: float = 28.0) -> list[tuple[str, float, float]]:
    """Per-speaker turns for ASR: merge short pauses, split anything longer than Whisper's window."""
    turns = []
    for spk in ann.labels():
        tl = ann.label_timeline(spk).support(collar=merge_gap)
        for seg in tl:
            n = max(1, int(seg.duration // max_len) + (seg.duration % max_len > 0))
            step = seg.duration / n
            for k in range(n):
                turns.append((spk, seg.start + k * step, seg.start + (k + 1) * step))
    return sorted(turns, key=lambda t: t[1])
