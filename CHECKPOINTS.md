# Checkpoints

Each checkpoint has a concrete pass condition. Do not start the next one until the
current one passes (unless marked parallel). Who: **Bạn** = Minh Quân, **CLI** =
Claude Code on the laptop, **Chat** = Claude in the planning chat.

Status: ⬜ todo · 🔄 in progress · ✅ passed · ⚠️ passed with caveats

---

## CP0: Code skeleton ✅
Data simulation, training, pipeline, evaluation commands exist and pass a smoke test
on Linux with fake data. (Chat, done 2026-12-02)

## CP1: Laptop environment ✅
- **Pass when:** `CAI_DAT.bat` ends with `XONG` and every line in step 4 is `OK`
  (train-seg may be `!!`), and `_selftest\run\eval.md` exists with DER = 0.0.
- **Who:** CLI runs it and fixes errors; Bạn double-clicks if CLI is not used.
- Notes: Smart App Control blocks `cocktail.exe`; use `cocktail.cmd`. SAC also blocks
  pandas 3.x and pyroomacoustics 0.8+/0.9 DLLs, so Windows pins `pandas<3` and
  `pyroomacoustics==0.7.7`. train-seg fails locally (torchcodec/FFmpeg), accepted.

## CP2: ViMix v1 data
- **2a.** ✅ (2026-12-02: `data\vivos` + `data\musan\noise` ready, see Log)
  VIVOS in `D:\cocktail-ASR\data\vivos` (must contain `train\prompts.txt` and
  `train\waves\`). Source: Zenodo record 7068130, file `vivos.tar.gz` (~1.4 GB,
  CC BY-NC-SA 4.0, academic use). (CLI downloads + extracts)
  MUSAN noise is optional and deferred to before 2c: the full archive is ~11 GB
  (openslr.org/17); without `--noise-dir` the simulator uses pink noise.
- **2b.** Small run `--counts train:100,dev:20,test:20 --save-sources` into
  `D:\cocktail-ASR\data\vimix_small`.
  **Pass when:** you listen to 5 random wavs and hear natural turn-taking with some
  interruptions; overlap_ratio mean printed is 0.05 to 0.20; RTTM of one file matches
  what you hear. (CLI runs, Bạn listens)
  **Status ✅ passed 2026-12-02** (Bạn listened: turn-taking natural, labels match,
  overlap at 0:33-0:36 of train_00041 audible; faint hiss = pink noise; voices a bit quiet).
  - overlap_ratio mean: train 0.129, dev 0.149, test 0.092 (all in 0.05–0.20) ✅
  - hours: train 1.77, dev 0.34, test 0.37; speakers train 53 / dev 6 / test 6, disjoint ✅
  - automatic label check: 99.86% of each speaker's source energy lies inside that
    speaker's own RTTM segments (334 tracks, worst 96.8%) ✅
  - Kaggle upload: `D:\cocktail-ASR\data\vimix-small.zip` (524 MB, top folder `vimix_small/`)
  - 5 random wavs to listen to (`random.seed(2026)`):
    1. `D:\cocktail-ASR\data\vimix_small\wav\test_00010.wav` (63 s, overlap 4.3%, SNR 7 dB, reverb)
    2. `D:\cocktail-ASR\data\vimix_small\wav\train_00041.wav` (41 s, overlap 6.6%, SNR 14 dB, reverb) ← compare with `rttm\train_00041.rttm`
    3. `D:\cocktail-ASR\data\vimix_small\wav\train_00088.wav` (70 s, overlap 2.3%, SNR 18 dB, reverb)
    4. `D:\cocktail-ASR\data\vimix_small\wav\train_00091.wav` (36 s, overlap 6.8%, SNR 20 dB, reverb)
    5. `D:\cocktail-ASR\data\vimix_small\wav\test_00006.wav` (37 s, overlap 1.2%, SNR 23 dB, reverb)
  - Noise is pink noise (vimix_small was generated before MUSAN was available).
- **2c.** Full run with the 2b feedback applied:
  `--counts train:2000,dev:200,test:200 --save-sources --noise-dir D:\cocktail-ASR\data\musan\noise`
  `--level-db -20 --speaker-split 0.7,0.15,0.15` (≈10 speakers in dev/test instead of 6), then
  `export-pyannote`. **Pass when:** report shows ~35 h train, ~3.5 h dev/test;
  zipped and uploaded as Kaggle Dataset `vimix-v1`. (CLI runs, Bạn uploads)
  **Status 🔄 (CLI part done 2026-12-03, waiting for Kaggle upload):**
  `D:\cocktail-ASR\data\vimix_v1` (simulate 2 min 25 s with 10 workers, seed 1234)

  | split | files | hours | speakers | 2 / 3-spk files | overlap mean (p10–p90) | reverb | SNR mean |
  |---|---|---|---|---|---|---|---|
  | train | 2000 | 34.95 | 45 | 998 / 1002 | 0.120 (0.023–0.230) | 71% | 15.1 dB |
  | dev | 200 | 3.59 | 10 | 90 / 110 | 0.106 (0.014–0.223) | 64% | 14.4 dB |
  | test | 200 | 3.60 | 10 | 105 / 95 | 0.112 (0.018–0.227) | 62% | 16.0 dB |

  - speakers disjoint across splits ✅; noise = MUSAN noise (930 files), SNR 5–25 dB.
  - label check on test: 99.89% of source energy inside own RTTM (494 tracks, worst 89.6%);
    measured speech level inside RTTM −23.1 dBFS (target `--level-db -20`; the gap is
    pauses inside segments and reverb).
  - disk: wav 4.6 GB, sources 12 GB. Kaggle zip `D:\cocktail-ASR\data\vimix-v1.zip`
    keeps `sources/` only for `test_*` (enough for SI-SDR eval): 4.54 GB, 7,710 files
    (2,400 wav, 200 test source folders, pyannote/ 10 files), zip integrity OK.
  - 3 random wavs to listen to (`random.seed(20261203)`):
    1. `D:\cocktail-ASR\data\vimix_v1\wav\train_00114.wav` (45 s, 2 spk, overlap 31.2%, SNR 19.7 dB, dry)
    2. `D:\cocktail-ASR\data\vimix_v1\wav\dev_00183.wav` (38 s, 2 spk, overlap 16.0%, SNR 10.1 dB, reverb)
    3. `D:\cocktail-ASR\data\vimix_v1\wav\train_00316.wav` (78 s, 3 spk, overlap 10.0%, SNR 6.2 dB, reverb)

## CP3: Real models work on Kaggle (parallel with CP2c)
- **Pre-req:** HF token with accepted conditions for `pyannote/segmentation-3.0` and
  `pyannote/speaker-diarization-community-1`, stored as Kaggle Secret `HF_TOKEN`;
  repo pushed to GitHub.
- **Pass when:** `LIMIT=5 bash scripts/kaggle_ablation.sh /kaggle/input/vimix-v1`
  finishes rows A, B, O and prints the comparison table; `txt/` transcripts are
  readable Vietnamese. Any code fix goes back to the repo.

## CP4: Baseline numbers
- **Pass when:** rows A, B, O on the full test split; `ablation.md` saved. This is the
  table to show when asking the lab for GPU time.

## CP5: Fine-tuned segmentation
- **Pass when:** `train-seg` from `pyannote/segmentation-3.0` converges (dev DER
  stops improving, early stopping), and rows C, D, E are added.
  **Success criterion for the contribution:** D beats A on cpWER, and C beats A on
  DER@overlap.

## CP6: Real test set
- 30 to 60 min of real Vietnamese multi-speaker recordings (group meetings),
  hand-labelled RTTM + transcripts in ViMix layout. **Pass when:** A and D evaluated
  on it; the sim-vs-real gap is reported.

## CP7: Demo
- Gradio app: upload audio, show speaker timeline and transcript, export .txt/.srt.
  **Pass when:** runs on Kaggle or a laptop with a 2-minute real recording.

## CP8: Report
- Data section (ViMix design + stats), model section (powerset segmentation, fine-tune
  setup), system section (overlap-gated separation + assignment), ablation tables by
  overlap bucket, error analysis, limitations.

---

## Log
- 2026-12-02: CP0 passed. CP1: pip install OK after excluding meeteval on Windows;
  self-test blocked by Smart App Control on cocktail.exe, switched to `python -m`.
- 2026-12-02: CP1 passed (CLI). Fixed SAC DLL blocks by pinning pandas<3 and
  pyroomacoustics==0.7.7 on Windows; self-test all OK, eval.md DER = 0.0, train-seg `!!`.
- 2026-12-02: CP2a VIVOS done (CLI): Zenodo 7068130 `vivos.tar.gz`, md5 OK, extracted to
  `data\vivos` (12,420 wavs, 65 speakers). Manifest `data\manifests\vivos.jsonl`:
  12,418 utts (2 dropped by duration filter), 15.67 h.
- 2026-12-02: CP2b CLI part done: simulate (8 workers, 50 s) + export-pyannote +
  `data\vimix-small.zip`. No errors (the PowerShell "NativeCommandError" line is only
  tqdm writing to stderr). Caveat: dev/test have only 6 speakers each (10% of 65);
  fine for a smoke set, consider `--speaker-split` for 2c.
- 2026-12-02: MUSAN noise done (CLI): openslr 17 `musan.tar.gz` (11,086,114,085 bytes),
  03:45–11:36. One network drop (curl exit 56 at ~10.54 GB); the retry loop resumed
  with `curl -C -` from that byte, no restart. md5 `0c472d4fc0c5141eca47ad1ffeb2a7df`
  (same as the value used by standard MUSAN recipes; openslr page shows none).
  Extracted only `musan/noise` -> `data\musan\noise` (930 wavs: free-sound 843 +
  sound-bible 87, all 16 kHz mono, 6.23 h, 687 MB); archive deleted.
  CP2a complete. Next: Bạn listens for 2b; 2c not started (use `--noise-dir
  D:\cocktail-ASR\data\musan\noise`).
- 2026-12-02: CP2b passed (listening OK). MUSAN noise extracted (930 wavs). Added
  `simulate --level-db`; CP2c settings updated (MUSAN, -20 dBFS, speaker split 0.7/0.15/0.15).
- 2026-12-03: CP2c CLI part done: simulate vimix_v1 (2400 files, 42.1 h, MUSAN noise,
  `--level-db -20 --speaker-split 0.7,0.15,0.15`), export-pyannote, `data\vimix-v1.zip`
  (4.54 GB, train/dev sources left out). No errors. Note: `*>` redirect in Windows
  PowerShell writes the simulate log as mixed UTF-16, so stats were recomputed from
  `meta/*.jsonl`. Waiting for Bạn to listen to 3 wavs and upload `vimix-v1` to Kaggle.
