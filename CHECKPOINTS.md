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

## CP3: Real models work on Kaggle ✅ (passed 2026-12-04, Version 2, 716 s on T4 x2)
- **Pre-req:** HF token with accepted conditions for `pyannote/segmentation-3.0` and
  `pyannote/speaker-diarization-community-1`, stored as Kaggle Secret `HF_TOKEN`;
  repo pushed to GitHub.
- **Pass when:** `LIMIT=5 bash scripts/kaggle_ablation.sh /kaggle/input/vimix-v1`
  finishes rows A, B, O and prints the comparison table; `txt/` transcripts are
  readable Vietnamese. Any code fix goes back to the repo.

## CP4: Baseline numbers ✅ (2026-12-04, 100 test files)
- **Pass when:** rows A, B, O on the full test split; `ablation.md` saved. This is the
  table to show when asking the lab for GPU time.

## CP5: Fine-tuned segmentation ✅ (2026-12-05)
- **Pass when:** `train-seg` from `pyannote/segmentation-3.0` converges (dev DER
  stops improving, early stopping), and rows C, D, E are added.
  **Success criterion for the contribution:** D beats A on cpWER, and C beats A on
  DER@overlap.

## CP6: Real test set 🔄 (started 2026-12-04, parallel with CP3-CP5)
- Record 15-20 min: 4 sessions x 4-5 min, 2-3 people, phone in the middle of the table,
  consent asked; 2 quiet rooms, 1 noisy, 1 with 3 people; encourage interruptions.
- Pre-label on Kaggle: `notebooks/cp6_prelabel.ipynb` (input = Dataset of recordings,
  any format) -> Output `cp6_prelabel.zip` with `<name>.wav` (16 kHz) + `<name>.srt`.
- Correct the .srt in Subtitle Edit: times, words, speaker tag `[name] text`.
  Speaker names only need to be consistent within one file. Overlap = 2 subtitles
  whose times overlap.
- `cocktail import-real --audio-dir <wav+srt folder> --out D:\cocktail-ASR\data\real_test`
- **Pass when:** A and D evaluated on `real_test`; sim-vs-real gap reported.

## CP7: Demo 🟡 (built; laptop --fake part passed 2026-12-06, Kaggle part pending)
Spec (`src/cocktail/app.py`, command `cocktail demo`, Gradio):
- Input: upload (wav/mp3/m4a) or microphone recording.
- Options: number of speakers (auto or 1-6); overlap separation on/off; diarizer = pretrained
  vs fine-tuned segmentation (`--segmentation <ckpt>` given at launch); ASR model = base or a
  merged LoRA dir (`--asr-model`, optional).
- Output: speaker-coloured transcript `[mm:ss - mm:ss] Người 1: ...`; timeline plot (one row per
  speaker, overlap regions shaded red); download .txt and .srt; optional audio players for the
  separated streams of the first few overlap regions.
- Compare mode: same audio through baseline and fine-tuned diarizer, two transcripts side by side.
- Reuse `cocktail.pipeline.run.process_file` (do not duplicate pipeline logic); load models once
  at startup and cache them; write outputs to a temp dir per request.
- Launch: `cocktail demo --segmentation <ckpt> [--asr-model DIR] [--share]`; `--share` gives a
  public gradio.live link (needed on Kaggle). Add `notebooks/cp7_demo.ipynb` that installs, finds
  the checkpoint in /kaggle/input and launches with --share.
- Must work offline in a smoke test with `--diarizer oracle`-like fakes: add a `--fake` flag using
  IdentitySeparator + DummyASR + a trivial diarizer, so the UI can be tested on the laptop (CPU,
  no Hugging Face download). Real models only run on Kaggle (no GPU / Smart App Control locally).
- Add `gradio` and `matplotlib` to dependencies (check Windows wheels; both are pure Python or
  have wheels).
- **Pass when:** `--fake` UI works on the laptop; on Kaggle a 2-minute recording produces a
  transcript + timeline through the public link; a 1-2 min screen recording saved as backup.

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
- 2026-12-04: deadline = 5 days. Plan: D1 CP3 + upload vimix-v1 + record; D2 CP4 (100 test
  files) + start CP5 + CP6 labels; D3 CP5 C/D + eval real; D4 demo + report; D5 report.
  Added `import-real`, ffmpeg fallback in load_audio, pyannote gets in-memory waveform,
  `notebooks/cp6_prelabel.ipynb`.
- 2026-12-04: CP3 passed (Kaggle test_ASR Version 2, commit ddc0ba8, vimix-small, LIMIT=5;
  version 1 failed with CUDA OOM, fixed by ASR on 2nd GPU + batch 4). Queue wait ~6 h for T4 x2.
  | run | DER | DER@ov | cpWER | ORC-WER | SI-SDRi | RTF |
  | A pretrained, no sep | 25.12 | 10.63 | 54.06 | 19.20 | - | 0.45 |
  | B pretrained, overlap sep | 25.12 | 10.63 | 52.53 | 17.86 | -8.22 | 0.50 |
  | O oracle diar, overlap sep | 0.00 | 0.00 | 10.12 | 10.12 | 4.93 | 0.55 |
  Reading: words are mostly right (ORC-WER 18-19%) but speaker attribution is the
  bottleneck (cpWER 54% vs ORC-WER 19%; DER 25% mostly outside overlap, e.g. two
  voices merged into one speaker in test_00001). Separation gives a small gain (-1.5
  cpWER). Next: CP4 on vimix-v1 (100 test files) + an `--oracle-num-speakers` row.
  Minor fixes: SepFormer device "cuda:0", transformers `dtype` instead of `torch_dtype`.
- 2026-12-04: CP4 done (Kaggle test_ASR Version 3, commit c4b430b, vimix-v1 test, LIMIT=100 =
  1.8 h audio, 11,820 s on T4 x2). Overall (per-bucket tables only for N and O in the log):
  | run | DER | DER@ov | cpWER | ORC-WER | SI-SDRi | RTF |
  | A pretrained, no sep | 17.58 | 20.06 | 34.86 | 16.21 | - | 0.43 |
  | B pretrained, overlap sep | 17.58 | 20.06 | 34.69 | 16.26 | -2.95 | 0.45 |
  | N pretrained + true #spk, overlap sep | 14.86 | 19.54 | 28.90 | 17.09 | -2.51 | 0.45 |
  | O oracle diar, overlap sep | 0.00 | 0.00 | 13.80 | 13.76 | -1.79 | 0.42 |
  Reading: (1) speaker attribution dominates: cpWER 34.9 vs ORC-WER 16.2; giving the true
  speaker count alone cuts cpWER by 6 points. (2) DER is worse inside overlap (20%) than
  overall (17.6%) -> target for fine-tuning. (3) SepFormer (WHAMR, English) does not help yet:
  SI-SDRi < 0 even with oracle labels and cpWER B ~ A. Needs row P (oracle, no sep) to measure.
  Next: CP5 notebook `notebooks/cp5_finetune.ipynb` = train-seg on vimix-v1 + rows C D F P.
  Ablation script: rows selectable with RUNS, new rows F (ft + true #spk) and P (oracle, no sep).
- 2026-12-04: CP5 Version 1 failed after 14 min: pyannote sampled a chunk 1 ms past the end
  of train_00696 because UEM durations came from rounded metadata (73.35 s vs 73.345 s).
  Fix: train-seg copies the protocol into <out>/protocol with UEMs cut to the real wav
  length (no dataset re-upload needed); export-pyannote now writes real lengths too.
- 2026-12-05: CP5 passed (Kaggle notebook_CP5 Version 2, commit 2496956, 14,998 s on T4 x2).
  Fine-tune of pyannote/segmentation-3.0 on vimix-v1: 20 epochs, best epoch 18; dev local DER
  17.76% (epoch 0) -> 13.74%, confusion 6.11% -> 4.0%. Checkpoint: Output of notebook_CP5,
  runs/seg/checkpoints/best-epoch=18.ckpt (save it as a Kaggle Dataset for the demo).
  Full ablation, vimix-v1 test, 100 files (1.8 h):
  | run | DER | DER@ov | cpWER | ORC-WER | SI-SDRi |
  | A pretrained, no sep | 17.58 | 20.06 | 34.86 | 16.21 | - |
  | B pretrained, overlap sep | 17.58 | 20.06 | 34.69 | 16.26 | -2.95 |
  | N pretrained + true #spk, overlap sep | 14.86 | 19.54 | 28.90 | 17.09 | -2.51 |
  | C fine-tuned, no sep | 9.11 | 14.55 | 21.51 | 15.98 | - |
  | D fine-tuned, overlap sep (proposed) | 9.11 | 14.55 | 20.75 | 15.20 | -1.03 |
  | F fine-tuned + true #spk, overlap sep | 8.03 | 13.95 | 18.90 | 14.96 | -1.30 |
  | P oracle diar, no sep | 0.00 | 0.00 | 14.57 | 14.53 | - |
  | O oracle diar, overlap sep | 0.00 | 0.00 | 13.80 | 13.76 | -1.79 |
  Success criteria met: D beats A on cpWER (34.86 -> 20.75, -14.1 pts, -40% rel.);
  C beats A on DER@overlap (20.06 -> 14.55). Fine-tuning roughly halves DER (17.6 -> 9.1).
  Overlap-gated separation gives a small but consistent cpWER gain (C->D -0.76, P->O -0.77)
  although SI-SDRi vs reverberant references is negative. D by overlap bucket not in log
  (tail cut); F buckets: 0-5% cpWER 10.3, 5-15% 18.3, 15-30% 26.0.
- 2026-12-06: CP7 built (CLI): `src/cocktail/app.py`, `cocktail demo`, `notebooks/cp7_demo.ipynb`.
  gradio 6.33 + matplotlib 3.11 install and import fine under Smart App Control. Laptop test:
  `demo --fake --selftest` OK (both diarizers x sep on/off) and a live server driven over HTTP with
  gradio_client (transcribe + compare) OK; added to the Windows self-test. Remaining: Kaggle run with
  a 2-minute real recording via the gradio.live link + screen recording.
- 2026-12-06: CP5b done (Kaggle notebook_CP5b Version 3, 13,060 s on T4 x2). LoRA r=32 on
  q/k/v/out of PhoWhisper-large (31.5 M trainable, 2%), 8,000 turns cut from ViMix train
  mixtures (8.1 h), 1 epoch, 500 steps. Dev turn WER 15.30% -> 12.82% (-16% rel.).
  | run (100 test files) | ASR | DER | cpWER | ORC-WER |
  | D fine-tuned seg + overlap sep | base | 9.11 | 20.75 | 15.20 |
  | D fine-tuned seg + overlap sep | LoRA | 9.11 | 23.92 | 18.94 |
  | P oracle diar, no sep | base | 0.00 | 14.57 | 14.53 |
  | P oracle diar, no sep | LoRA | 0.00 | 13.97 | 13.96 |
  Reading: LoRA helps when the input looks like training (one utterance per turn: dev,
  P -0.6) but hurts inside the full pipeline (D +3.2). Likely train/test mismatch: pyannote
  turns can merge several utterances (up to 28 s) and contain separated-stream patches,
  while training turns are single utterances; a fine-tuned model may stop after the first
  sentence (deletions). Decision: final system keeps base PhoWhisper (D = 20.75); report
  LoRA as an ablation. Possible follow-up: cut turns at pauses to <= 10 s, or train on
  pyannote-style merged turns.
