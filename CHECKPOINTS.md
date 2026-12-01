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
- **2a.** VIVOS in `D:\cocktail-ASR\data\vivos` (must contain `train\prompts.txt` and
  `train\waves\`). Source: Zenodo record 7068130, file `vivos.tar.gz` (~1.4 GB,
  CC BY-NC-SA 4.0, academic use). (CLI downloads + extracts)
  MUSAN noise is optional and deferred to before 2c: the full archive is ~11 GB
  (openslr.org/17); without `--noise-dir` the simulator uses pink noise.
- **2b.** Small run `--counts train:100,dev:20,test:20 --save-sources` into
  `D:\cocktail-ASR\data\vimix_small`.
  **Pass when:** you listen to 5 random wavs and hear natural turn-taking with some
  interruptions; overlap_ratio mean printed is 0.05 to 0.20; RTTM of one file matches
  what you hear. (CLI runs, Bạn listens)
- **2c.** Full run `--counts train:2000,dev:200,test:200 --save-sources`, then
  `export-pyannote`. **Pass when:** report shows ~35 h train, ~3.5 h dev/test;
  zipped and uploaded as Kaggle Dataset `vimix-v1`. (CLI runs, Bạn uploads)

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
