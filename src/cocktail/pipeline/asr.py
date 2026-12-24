"""Speech recognition on per-speaker segments (each <= 30 s).

Backends
--------
transformers    Hugging Face pipeline. Default model vinai/PhoWhisper-large (Vietnamese).
faster-whisper  CTranslate2 Whisper, 2-4x faster and lighter on a T4. Takes a size
                ("large-v3") or a folder with a CTranslate2-converted model.
dummy           Returns a placeholder string (tests).
"""

from __future__ import annotations

import numpy as np

from cocktail import SAMPLE_RATE as SR


class TransformersASR:
    def __init__(self, model: str = "vinai/PhoWhisper-large", device: str | None = None, batch_size: int = 4, language: str = "vi"):
        import torch
        from transformers import pipeline

        if device is None:
            device = "cuda:0" if torch.cuda.is_available() else "cpu"
        cuda = device.startswith("cuda")
        self.pipe = pipeline(
            "automatic-speech-recognition",
            model=model,
            device=device,
            dtype=torch.float16 if cuda else torch.float32,  # `torch_dtype` is deprecated in recent transformers
        )
        self.batch_size = batch_size
        self.generate_kwargs = {"task": "transcribe", "language": language} if language else {"task": "transcribe"}

    def __call__(self, chunks: list[np.ndarray]) -> list[str]:
        if not chunks:
            return []
        inputs = [{"raw": c.astype(np.float32), "sampling_rate": SR} for c in chunks]
        outs = self.pipe(inputs, batch_size=self.batch_size, generate_kwargs=self.generate_kwargs)
        return [o["text"].strip() for o in outs]

    def redecode(self, chunks: list[np.ndarray]) -> list[str]:
        """Second pass for chunks flagged by the repetition guard: one at a time, with an
        n-gram block, a repetition penalty and a token budget tied to the audio length."""
        texts = []
        for c in chunks:
            kw = dict(self.generate_kwargs, no_repeat_ngram_size=3, repetition_penalty=1.3,
                      max_new_tokens=int(10 * len(c) / SR) + 12)
            o = self.pipe({"raw": c.astype(np.float32), "sampling_rate": SR}, generate_kwargs=kw)
            texts.append(o["text"].strip())
        return texts


class FasterWhisperASR:
    def __init__(self, model: str = "large-v3", device: str | None = None, language: str = "vi", beam_size: int = 5):
        import torch
        from faster_whisper import WhisperModel

        if device is None:
            device = "cuda:0" if torch.cuda.is_available() else "cpu"
        cuda = device.startswith("cuda")
        index = int(device.split(":")[1]) if cuda and ":" in device else 0
        self.model = WhisperModel(model, device="cuda" if cuda else "cpu", device_index=index,
                                  compute_type="float16" if cuda else "int8")
        self.language, self.beam_size = language, beam_size

    def __call__(self, chunks: list[np.ndarray]) -> list[str]:
        texts = []
        for c in chunks:
            segs, _ = self.model.transcribe(
                c.astype(np.float32), language=self.language, beam_size=self.beam_size, vad_filter=False,
                condition_on_previous_text=False,
            )
            texts.append(" ".join(s.text.strip() for s in segs).strip())
        return texts

    def redecode(self, chunks: list[np.ndarray]) -> list[str]:
        texts = []
        for c in chunks:
            segs, _ = self.model.transcribe(
                c.astype(np.float32), language=self.language, beam_size=self.beam_size, vad_filter=False,
                condition_on_previous_text=False, repetition_penalty=1.3, no_repeat_ngram_size=3,
            )
            texts.append(" ".join(s.text.strip() for s in segs).strip())
        return texts


class DummyASR:
    def __call__(self, chunks: list[np.ndarray]) -> list[str]:
        return [f"đoạn {len(c) / SR:.1f} giây" for c in chunks]


def build_asr(name: str, model: str | None = None, device: str | None = None, batch_size: int = 4, language: str = "vi"):
    if name == "transformers":
        return TransformersASR(model or "vinai/PhoWhisper-large", device, batch_size, language)
    if name == "faster-whisper":
        return FasterWhisperASR(model or "large-v3", device, language)
    if name == "dummy":
        return DummyASR()
    raise ValueError(f"unknown ASR backend {name!r}")
