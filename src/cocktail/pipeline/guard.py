"""Guards against the two failure modes seen on real recordings (report, section 4.9).

1. Repetition loops.  On laughter, music or very short clips Whisper's decoder can
   lock onto a token and emit it dozens of times ("há há há ...", "bảy bảy bảy ...").
   `check_text` flags such output with two cheap signals:
     - gzip compression ratio of the text (Whisper itself uses > 2.4 as a
       hallucination signal: a looping string compresses very well);
     - speaking rate: more than `max_wps` words per second of audio is not human
       speech (Vietnamese conversation is ~3-6 syllables/s).
   A flagged chunk is decoded again with an n-gram block and a repetition penalty;
   if it is still flagged, repeated runs are collapsed, and the text is dropped if
   nothing meaningful remains.

2. Non-speech turns.  Laughter, music and sound effects are detected as "speech" by
   the diarizer (it was trained on read speech + noise only).  `NonSpeechFilter`
   runs an AudioSet tagger (AST) on every turn and drops the turn from ASR when
   laughter / music / other non-speech sounds dominate speech.

Everything here is a pure function or a small class so it can be unit-tested
without GPU (see tests/test_guard.py).
"""

from __future__ import annotations

import gzip
import re
from dataclasses import dataclass, field

import numpy as np

from cocktail import SAMPLE_RATE as SR

_WORD = re.compile(r"\w+", re.UNICODE)


def compression_ratio(text: str) -> float:
    b = text.encode("utf-8")
    return len(b) / len(gzip.compress(b)) if b else 0.0


def words_per_second(text: str, duration: float) -> float:
    return len(_WORD.findall(text)) / max(duration, 0.1)


def collapse_repeats(text: str, max_ngram: int = 4, keep: int = 1) -> str:
    """Collapse runs of the same 1..max_ngram-gram repeated more than `keep`+1 times.

    'há há há há' -> 'há';  'từ từ đi nhá từ từ đi nhá từ từ đi nhá' -> 'từ từ đi nhá'.
    Two repeats are kept untouched ('từ từ' is ordinary Vietnamese)."""
    words = text.split()
    changed = True
    while changed:
        changed = False
        for n in range(1, max_ngram + 1):
            i, out = 0, []
            while i < len(words):
                gram = words[i:i + n]
                j = i + n
                reps = 1
                while words[j:j + n] == gram and len(gram) == n:
                    reps += 1
                    j += n
                if reps > 2:
                    out.extend(gram * keep)
                    i = j
                    changed = True
                else:
                    out.append(words[i])
                    i += 1
            words = out
    return " ".join(words)


@dataclass
class TextGuard:
    max_ratio: float = 2.4
    max_wps: float = 7.0
    min_words_after_collapse: int = 2
    stats: dict = field(default_factory=lambda: {"checked": 0, "flagged": 0, "redecoded_ok": 0, "collapsed": 0, "dropped": 0})

    def is_bad(self, text: str, duration: float) -> bool:
        if not text:
            return False
        return compression_ratio(text) > self.max_ratio or words_per_second(text, duration) > self.max_wps

    def clean(self, text: str, duration: float) -> str:
        """Last resort for text that is still flagged after re-decoding."""
        t = collapse_repeats(text)
        if len(_WORD.findall(t)) < self.min_words_after_collapse or self.is_bad(t, duration):
            self.stats["dropped"] += 1
            return ""
        self.stats["collapsed"] += 1
        return t


class GuardedASR:
    """Wraps an ASR backend: decode, flag loops, re-decode flagged chunks with
    anti-repetition settings, then collapse / drop what is still bad."""

    def __init__(self, asr, guard: TextGuard | None = None):
        self.asr, self.guard = asr, guard or TextGuard()

    @property
    def stats(self) -> dict:
        return self.guard.stats

    def __call__(self, chunks: list[np.ndarray]) -> list[str]:
        texts = self.asr(chunks)
        durs = [len(c) / SR for c in chunks]
        self.guard.stats["checked"] += len(texts)
        bad = [i for i, (t, d) in enumerate(zip(texts, durs)) if self.guard.is_bad(t, d)]
        self.guard.stats["flagged"] += len(bad)
        if bad and hasattr(self.asr, "redecode"):
            again = self.asr.redecode([chunks[i] for i in bad])
            for i, t in zip(bad, again):
                texts[i] = t
        for i in bad:
            if self.guard.is_bad(texts[i], durs[i]):
                texts[i] = self.guard.clean(texts[i], durs[i])
            else:
                self.guard.stats["redecoded_ok"] += 1
        return texts


# ------------------------------------------------------------------ non-speech filter
NON_SPEECH_KEYS = ("laugh", "giggle", "chuckle", "snicker", "music", "singing", "song", "applause",
                   "cheering", "whistl", "sound effect", "cartoon", "boing", "honk", "beep")


@dataclass
class TurnDecision:
    keep: bool
    speech: float
    non_speech: float
    top: str


class NonSpeechFilter:
    """AudioSet tagger on each turn; drop turns where non-speech sounds dominate.

    Decision on the window-averaged probabilities:
        drop  if  p(speech) < min_speech  and  p(non_speech) > p(speech)
    where p(non_speech) is the max over laughter / music / sound-effect classes."""

    def __init__(self, model: str = "MIT/ast-finetuned-audioset-10-10-0.4593", device: str | None = None,
                 min_speech: float = 0.5, window: float = 10.0, tagger=None):
        self.min_speech, self.window = min_speech, window
        self.stats = {"checked": 0, "dropped": 0}
        if tagger is not None:  # tests: tagger(list[np.ndarray]) -> list[dict[label, prob]]
            self.tagger = tagger
            return
        import torch
        from transformers import ASTFeatureExtractor, ASTForAudioClassification

        self.device = device or ("cuda:0" if torch.cuda.is_available() else "cpu")
        self.fe = ASTFeatureExtractor.from_pretrained(model)
        self.model = ASTForAudioClassification.from_pretrained(model).to(self.device).eval()
        labels = self.model.config.id2label
        self.speech_ids = [i for i, l in labels.items()
                           if ("speech" in l.lower() and "synthesi" not in l.lower()) or l.lower() in ("conversation", "narration, monologue")]
        self.non_ids = [i for i, l in labels.items() if any(k in l.lower() for k in NON_SPEECH_KEYS)]
        if not self.speech_ids or not self.non_ids:
            raise RuntimeError(f"AudioSet labels not found in {model}: speech={len(self.speech_ids)} non={len(self.non_ids)}")
        print(f">> non-speech filter: {len(self.speech_ids)} speech labels, {len(self.non_ids)} non-speech labels")
        self.labels = labels
        self.tagger = self._tag

    def _tag(self, clips: list[np.ndarray]) -> list[dict]:
        import torch

        out = []
        for i in range(0, len(clips), 8):
            batch = clips[i:i + 8]
            feats = self.fe(batch, sampling_rate=SR, return_tensors="pt").input_values.to(self.device)
            with torch.no_grad():
                p = torch.sigmoid(self.model(feats).logits).cpu().numpy()
            for row in p:
                top = int(row.argmax())
                out.append({"speech": float(row[self.speech_ids].max()), "non_speech": float(row[self.non_ids].max()),
                            "top": self.labels[top]})
        return out

    def decide(self, chunks: list[np.ndarray]) -> list[TurnDecision]:
        win = int(self.window * SR)
        clips, owner = [], []
        for k, c in enumerate(chunks):
            for a in range(0, max(len(c), 1), win):
                seg = c[a:a + win]
                if len(seg) >= int(0.3 * SR) or a == 0:
                    clips.append(seg.astype(np.float32))
                    owner.append(k)
        try:
            tags = self.tagger(clips) if clips else []
        except Exception as e:  # noqa: BLE001 - never lose a transcript because of the filter
            print(f"!! non-speech filter failed ({type(e).__name__}: {e}); keeping all turns")
            self.stats["errors"] = self.stats.get("errors", 0) + 1
            tags = []
        agg: dict[int, list[dict]] = {}
        for k, t in zip(owner, tags):
            agg.setdefault(k, []).append(t)
        res = []
        for k in range(len(chunks)):
            ts = agg.get(k) or [{"speech": 1.0, "non_speech": 0.0, "top": "?"}]
            sp = float(np.mean([t["speech"] for t in ts]))
            ns = float(np.mean([t["non_speech"] for t in ts]))
            keep = not (sp < self.min_speech and ns > sp)
            res.append(TurnDecision(keep, sp, ns, ts[0]["top"]))
        self.stats["checked"] += len(res)
        self.stats["dropped"] += sum(not r.keep for r in res)
        return res
