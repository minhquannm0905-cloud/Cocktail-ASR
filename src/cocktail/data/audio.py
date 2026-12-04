"""Audio I/O and lightweight signal helpers shared by data tools."""

from __future__ import annotations

from math import gcd
from pathlib import Path

import numpy as np
import soundfile as sf
from scipy.signal import resample_poly

from cocktail import SAMPLE_RATE


def _ffmpeg_decode(path: str | Path, sr: int) -> np.ndarray:
    """Decode formats soundfile cannot read (m4a/aac/mp4 from phones) with the ffmpeg CLI."""
    import shutil
    import subprocess

    if not shutil.which("ffmpeg"):
        raise RuntimeError(
            f"Cannot read {path}: soundfile does not support this format and ffmpeg is not installed. "
            "Convert it to .wav first (e.g. on Kaggle, which has ffmpeg)."
        )
    out = subprocess.run(
        ["ffmpeg", "-nostdin", "-v", "error", "-i", str(path), "-ac", "1", "-ar", str(sr), "-f", "f32le", "-"],
        check=True,
        capture_output=True,
    ).stdout
    return np.frombuffer(out, dtype=np.float32).copy()


def load_audio(path: str | Path, sr: int = SAMPLE_RATE) -> np.ndarray:
    """Read a file as mono float32 at `sr` Hz (wav/flac/ogg natively, other formats via ffmpeg)."""
    try:
        x, file_sr = sf.read(str(path), dtype="float32", always_2d=True)
    except (getattr(sf, "LibsndfileError", RuntimeError), RuntimeError, TypeError):
        return _ffmpeg_decode(path, sr)
    x = x.mean(axis=1)
    if file_sr != sr:
        g = gcd(file_sr, sr)
        x = resample_poly(x, sr // g, file_sr // g).astype(np.float32)
    return x


def save_audio(path: str | Path, x: np.ndarray, sr: int = SAMPLE_RATE) -> None:
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    sf.write(str(path), x.astype(np.float32), sr, subtype="PCM_16")


def audio_duration(path: str | Path) -> float:
    info = sf.info(str(path))
    return info.frames / info.samplerate


def rms(x: np.ndarray) -> float:
    return float(np.sqrt(np.mean(x.astype(np.float64) ** 2) + 1e-12))


def set_rms_db(x: np.ndarray, target_db: float) -> np.ndarray:
    """Scale `x` so its RMS (over active frames) equals `target_db` dBFS."""
    target = 10 ** (target_db / 20)
    return x * (target / rms(x))


def energy_segments(
    x: np.ndarray,
    sr: int = SAMPLE_RATE,
    frame: float = 0.025,
    hop: float = 0.010,
    threshold_db: float = -35.0,
    min_gap: float = 0.3,
    min_dur: float = 0.1,
) -> list[tuple[float, float]]:
    """Energy-based VAD for clean, single-speaker utterances.

    Returns speech regions (seconds) relative to the start of `x`. The threshold is
    relative to the loudest frame, so it adapts to the recording level. Gaps shorter
    than `min_gap` are bridged, so ordinary pauses between words stay inside one
    segment and only real pauses split it.
    """
    n_frame, n_hop = int(frame * sr), int(hop * sr)
    if len(x) < n_frame:
        return [(0.0, len(x) / sr)] if len(x) else []
    n = 1 + (len(x) - n_frame) // n_hop
    idx = np.arange(n_frame)[None, :] + n_hop * np.arange(n)[:, None]
    energy = 10 * np.log10(np.mean(x[idx].astype(np.float64) ** 2, axis=1) + 1e-12)
    active = energy > energy.max() + threshold_db

    segs: list[list[float]] = []
    for i in np.flatnonzero(active):
        s, e = i * hop, i * hop + frame
        if segs and s - segs[-1][1] <= min_gap:
            segs[-1][1] = e
        else:
            segs.append([s, e])
    total = len(x) / sr
    return [(s, min(e, total)) for s, e in segs if e - s >= min_dur]


def pink_noise(n: int, rng: np.random.Generator) -> np.ndarray:
    """1/f noise via spectral shaping of white noise."""
    white = rng.standard_normal(n)
    spec = np.fft.rfft(white)
    f = np.arange(len(spec), dtype=np.float64)
    f[0] = 1.0
    spec /= np.sqrt(f)
    out = np.fft.irfft(spec, n=n)
    return (out / (np.abs(out).max() + 1e-9)).astype(np.float32)
