"""ViMix: simulate multi-speaker conversations with controlled overlap.

Each conversation is built turn by turn from single-speaker utterances:

* the next speaker is always different from the one currently holding the floor;
* with probability `overlap_prob` the new turn starts *before* the current one ends
  (an interruption or backchannel), otherwise after a short pause;
* at most `max_concurrent` people talk at once (default 2, like real meetings);
* every speaker is convolved with its own room impulse response from one shared
  simulated room, then background noise is added at a random SNR.

Because we placed every utterance ourselves, the labels are exact: RTTM for
diarization / VAD / OSD, SegLST JSON with transcripts for cpWER, and (optionally)
the reverberant per-speaker tracks for separation SI-SDR.

Speakers are split into disjoint train / dev / test pools, so test conversations
only contain voices the model never saw during training.
"""

from __future__ import annotations

import json
import random
from dataclasses import asdict, dataclass, field
from multiprocessing import Pool
from pathlib import Path

import numpy as np
from scipy.signal import fftconvolve
from tqdm import tqdm

from cocktail import SAMPLE_RATE as SR
from cocktail.data.audio import energy_segments, load_audio, pink_noise, rms, save_audio, set_rms_db
from cocktail.data.manifest import read_manifest

NOISE_EXT = {".wav", ".flac"}


@dataclass
class SimConfig:
    duration: tuple[float, float] = (30.0, 90.0)  # target conversation length (s)
    speakers: tuple[int, ...] = (2, 3)  # number of speakers per conversation, sampled uniformly
    overlap_prob: tuple[float, float] = (0.1, 0.5)  # per-conversation P(turn overlaps), sampled uniformly
    overlap: tuple[float, float] = (0.3, 3.0)  # overlap length when a turn overlaps (s)
    pause: tuple[float, float] = (0.1, 1.5)  # silence between non-overlapping turns (s)
    max_concurrent: int = 2
    level_db: float = -25.0  # mean speech level (dBFS)
    level_jitter: float = 5.0  # +/- dB per speaker, so voices are not equally loud
    rir_prob: float = 0.7
    rt60: tuple[float, float] = (0.2, 0.7)
    noise_prob: float = 1.0
    snr: tuple[float, float] = (5.0, 25.0)  # dB, relative to the speech mixture
    babble_prob: float = 0.0  # unlabeled background talkers (true "cocktail party")
    babble_snr: tuple[float, float] = (10.0, 20.0)
    save_sources: bool = False
    noise_files: list[str] = field(default_factory=list)


# ---------------------------------------------------------------- worker state
_POOLS: dict[str, dict[str, list[dict]]] = {}
_CFG: SimConfig | None = None
_OUT: Path | None = None


def _init_worker(pools, cfg, out):
    global _POOLS, _CFG, _OUT
    _POOLS, _CFG, _OUT = pools, cfg, out


# ---------------------------------------------------------------- helpers
def _trim(x: np.ndarray) -> tuple[np.ndarray, list[tuple[float, float]]]:
    """Cut leading/trailing silence and return the speech regions of what is left."""
    segs = energy_segments(x)
    if not segs:
        return x, [(0.0, len(x) / SR)]
    a = max(0, int((segs[0][0] - 0.05) * SR))
    b = min(len(x), int((segs[-1][1] + 0.05) * SR))
    off = a / SR
    return x[a:b], [(max(0.0, s - off), e - off) for s, e in segs]


def _room_rirs(n_src: int, rng: np.random.Generator) -> list[np.ndarray] | None:
    import pyroomacoustics as pra

    for _ in range(5):
        dims = rng.uniform([3.0, 3.0, 2.5], [8.0, 7.0, 3.5])
        rt60 = rng.uniform(*_CFG.rt60)
        try:
            e_abs, max_order = pra.inverse_sabine(rt60, dims)
        except ValueError:  # room too small for that RT60
            continue
        room = pra.ShoeBox(dims, fs=SR, materials=pra.Material(e_abs), max_order=min(max_order, 12))
        mic = np.array([rng.uniform(0.8, dims[0] - 0.8), rng.uniform(0.8, dims[1] - 0.8), rng.uniform(0.7, 1.5)])
        for _ in range(n_src):
            while True:
                p = np.array([rng.uniform(0.5, dims[0] - 0.5), rng.uniform(0.5, dims[1] - 0.5), rng.uniform(1.2, 1.9)])
                if np.linalg.norm(p - mic) > 0.5:
                    break
            room.add_source(p)
        room.add_microphone(mic)
        room.compute_rir()
        return [np.asarray(room.rir[0][i], dtype=np.float32) for i in range(n_src)]
    return None


def _reverb(track: np.ndarray, rir: np.ndarray) -> np.ndarray:
    shift = int(np.argmax(np.abs(rir)))  # keep the direct path aligned with the labels
    y = fftconvolve(track, rir)[shift : shift + len(track)]
    return y.astype(np.float32)


def _noise(n: int, rng: np.random.Generator) -> np.ndarray:
    if _CFG.noise_files:
        x = load_audio(_CFG.noise_files[rng.integers(len(_CFG.noise_files))])
        if len(x) < n:
            x = np.tile(x, n // max(len(x), 1) + 1)
        start = rng.integers(0, len(x) - n + 1)
        return x[start : start + n]
    return pink_noise(n, rng)


def _place(durations_fn, speakers: list[str], target: float, rng: random.Random, cfg: SimConfig):
    """Lay out turns on a timeline. Yields (speaker, start) pairs via the returned list."""
    p_ov = rng.uniform(*cfg.overlap_prob)
    turns: list[tuple[str, float, float, int]] = []  # speaker, start, end, utt index
    end_all = 0.0
    while end_all < target:
        floor = max(turns, key=lambda t: t[2]) if turns else None
        choices = [s for s in speakers if floor is None or s != floor[0]]
        spk = rng.choice(choices)
        idx, dur = durations_fn(spk)

        if floor is None:
            start = rng.uniform(0.2, 1.0)
        else:
            start = None
            if rng.random() < p_ov:
                ends = sorted((t[2] for t in turns), reverse=True)
                # at time `start` fewer than max_concurrent turns may still be running
                lb = ends[cfg.max_concurrent - 1] if len(ends) >= cfg.max_concurrent else 0.0
                lb = max(lb, floor[1] + 0.3)
                cand = end_all - rng.uniform(*cfg.overlap)
                cand = max(cand, lb)
                if cand < end_all - 0.05:
                    start = cand
            if start is None:
                start = end_all + rng.uniform(*cfg.pause)
            own = [t[2] for t in turns if t[0] == spk]
            if own:  # a person cannot overlap themself
                start = max(start, max(own) + 0.05)

        turns.append((spk, start, start + dur, idx))
        end_all = max(end_all, start + dur)
    return turns


def _overlap_stats(segments: list[tuple[str, float, float]], total: float) -> tuple[float, float]:
    n = int(np.ceil(total * 100)) + 1
    count = np.zeros(n, dtype=np.int16)
    for _, s, e in segments:
        count[int(s * 100) : int(e * 100)] += 1
    speech = float((count >= 1).sum()) / 100
    overlap = float((count >= 2).sum()) / 100
    return speech, overlap


def _clean_label(s: str) -> str:
    return "".join(c if c.isalnum() or c in "-_" else "_" for c in s)


# ---------------------------------------------------------------- one conversation
def _make_conversation(job: tuple[str, int, int]) -> dict:
    split, index, seed = job
    cfg, pool = _CFG, _POOLS[split]
    rng = random.Random(seed)
    nrng = np.random.default_rng(seed)

    n_spk = rng.choice([k for k in cfg.speakers if k <= len(pool)])
    speakers = rng.sample(sorted(pool), n_spk)
    target = rng.uniform(*cfg.duration)

    # load lazily; each speaker draws utterances without replacement where possible
    cache: dict[tuple[str, int], tuple[np.ndarray, list]] = {}
    remaining = {s: rng.sample(range(len(pool[s])), len(pool[s])) for s in speakers}

    def draw(spk):
        if not remaining[spk]:
            remaining[spk] = rng.sample(range(len(pool[spk])), len(pool[spk]))
        i = remaining[spk].pop()
        if (spk, i) not in cache:
            cache[(spk, i)] = _trim(load_audio(pool[spk][i]["audio"]))
        return i, len(cache[(spk, i)][0]) / SR

    turns = _place(draw, speakers, target, rng, cfg)
    total = max(t[2] for t in turns) + 0.5
    n = int(total * SR)

    gain_db = {s: cfg.level_db + rng.uniform(-cfg.level_jitter, cfg.level_jitter) for s in speakers}
    tracks = {s: np.zeros(n, dtype=np.float32) for s in speakers}
    segments: list[tuple[str, float, float]] = []
    seglst: list[dict] = []
    uri = f"{split}_{index:05d}"

    for spk, start, end, i in turns:
        x, segs = cache[(spk, i)]
        x = set_rms_db(x, gain_db[spk])
        a = int(start * SR)
        b = min(n, a + len(x))
        tracks[spk][a:b] += x[: b - a]
        label = _clean_label(spk)
        segments += [(label, start + s, start + e) for s, e in segs]
        seglst.append(
            {
                "session_id": uri,
                "speaker": label,
                "start_time": round(start, 3),
                "end_time": round(end, 3),
                "words": pool[spk][i].get("text", ""),
            }
        )

    rt60_used = None
    if rng.random() < cfg.rir_prob:
        rirs = _room_rirs(len(speakers), nrng)
        if rirs is not None:
            rt60_used = True
            for s, r in zip(speakers, rirs):
                tracks[s] = _reverb(tracks[s], r)

    mix = np.sum(list(tracks.values()), axis=0)
    speech_rms = rms(mix[np.abs(mix) > 1e-4]) if np.any(np.abs(mix) > 1e-4) else rms(mix)

    snr = None
    if rng.random() < cfg.noise_prob:
        snr = rng.uniform(*cfg.snr)
        noise = _noise(n, nrng)
        mix = mix + noise * (speech_rms / (rms(noise) * 10 ** (snr / 20)))

    if cfg.babble_prob and rng.random() < cfg.babble_prob:
        others = [s for s in pool if s not in speakers]
        if others:
            babble = np.zeros(n, dtype=np.float32)
            for s in rng.sample(others, min(len(others), rng.randint(3, 6))):
                pos = 0
                while pos < n:
                    x = load_audio(rng.choice(pool[s])["audio"])
                    seg = x[: n - pos]
                    babble[pos : pos + len(seg)] += set_rms_db(seg, cfg.level_db)
                    pos += len(seg)
            bsnr = rng.uniform(*cfg.babble_snr)
            mix = mix + babble * (speech_rms / (rms(babble) * 10 ** (bsnr / 20)))

    peak = float(np.abs(mix).max())
    scale = 0.9 / peak if peak > 0.9 else 1.0
    save_audio(_OUT / "wav" / f"{uri}.wav", mix * scale)
    if cfg.save_sources:
        for s, t in tracks.items():
            save_audio(_OUT / "sources" / uri / f"{_clean_label(s)}.wav", t * scale)

    segments.sort(key=lambda t: t[1])
    with open(_OUT / "rttm" / f"{uri}.rttm", "w", encoding="utf-8") as fh:
        for spk, s, e in segments:
            fh.write(f"SPEAKER {uri} 1 {s:.3f} {e - s:.3f} <NA> <NA> {spk} <NA> <NA>\n")
    with open(_OUT / "seglst" / f"{uri}.json", "w", encoding="utf-8") as fh:
        json.dump(seglst, fh, ensure_ascii=False, indent=1)

    speech, overlap = _overlap_stats(segments, total)
    return {
        "uri": uri,
        "split": split,
        "duration": round(total, 2),
        "num_speakers": n_spk,
        "num_turns": len(turns),
        "speech": round(speech, 2),
        "overlap": round(overlap, 2),
        "overlap_ratio": round(overlap / speech, 4) if speech else 0.0,
        "snr": None if snr is None else round(snr, 1),
        "reverb": bool(rt60_used),
    }


# ---------------------------------------------------------------- entry point
def split_speakers(manifest: list[dict], ratios: tuple[float, float, float], seed: int):
    by_spk: dict[str, list[dict]] = {}
    for it in manifest:
        by_spk.setdefault(it["speaker"], []).append(it)
    spks = sorted(by_spk)
    random.Random(seed).shuffle(spks)
    n = len(spks)
    n_dev = max(1, round(n * ratios[1])) if ratios[1] > 0 else 0
    n_test = max(1, round(n * ratios[2])) if ratios[2] > 0 else 0
    n_train = n - n_dev - n_test
    groups = {
        "train": spks[:n_train],
        "dev": spks[n_train : n_train + n_dev],
        "test": spks[n_train + n_dev :],
    }
    return {k: {s: by_spk[s] for s in v} for k, v in groups.items()}


def simulate(
    manifest_path: str | Path,
    out_dir: str | Path,
    counts: dict[str, int],
    cfg: SimConfig,
    speaker_ratios: tuple[float, float, float] = (0.8, 0.1, 0.1),
    noise_dirs: list[str] | None = None,
    workers: int = 4,
    seed: int = 1234,
) -> dict:
    out = Path(out_dir)
    for sub in ("wav", "rttm", "seglst", "meta"):
        (out / sub).mkdir(parents=True, exist_ok=True)

    for d in noise_dirs or []:
        cfg.noise_files += sorted(str(p) for p in Path(d).rglob("*") if p.suffix.lower() in NOISE_EXT)

    pools = split_speakers(read_manifest(manifest_path), speaker_ratios, seed)
    for split, k in counts.items():
        if k and len(pools[split]) < min(cfg.speakers):
            raise SystemExit(f"Split '{split}' has {len(pools[split])} speakers; need >= {min(cfg.speakers)}.")

    (out / "speakers.json").write_text(
        json.dumps({k: sorted(v) for k, v in pools.items()}, ensure_ascii=False, indent=1), encoding="utf-8"
    )
    (out / "config.json").write_text(json.dumps(asdict(cfg) | {"seed": seed}, indent=1), encoding="utf-8")

    split_offset = {"train": 0, "dev": 1, "test": 2}
    jobs = [
        (split, i, seed * 1_000_003 + split_offset.get(split, 3) * 10_000_000 + i)
        for split, k in counts.items()
        for i in range(k)
    ]
    summary: dict[str, list[dict]] = {s: [] for s in counts}
    with Pool(workers, initializer=_init_worker, initargs=(pools, cfg, out)) as p:
        for meta in tqdm(p.imap_unordered(_make_conversation, jobs, chunksize=4), total=len(jobs), desc="simulate"):
            summary[meta["split"]].append(meta)

    report = {}
    for split, metas in summary.items():
        metas.sort(key=lambda m: m["uri"])
        with open(out / "meta" / f"{split}.jsonl", "w", encoding="utf-8") as fh:
            for m in metas:
                fh.write(json.dumps(m) + "\n")
        if metas:
            ratios = np.array([m["overlap_ratio"] for m in metas])
            report[split] = {
                "conversations": len(metas),
                "hours": round(sum(m["duration"] for m in metas) / 3600, 2),
                "speakers_in_pool": len(pools[split]),
                "overlap_ratio_mean": round(float(ratios.mean()), 3),
                "overlap_ratio_p10_p90": [round(float(np.quantile(ratios, q)), 3) for q in (0.1, 0.9)],
            }
    return report
