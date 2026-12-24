# CLAUDE.md: context for Claude Code in this repo

## The project
Individual course project ("bài tập lớn") by Minh Quân, an AI undergraduate: the
**cocktail party problem** for Vietnamese, delivered as an internal speech-to-text
product (multi-speaker audio in, "who said what, when" transcript out).
The course requires a **contribution on model and data**:

- **Data:** ViMix, simulated Vietnamese multi-speaker conversations with controlled
  overlap, reverb and noise, plus exact labels (`cocktail simulate`), plus a small
  real, hand-labelled test set (planned).
- **Model:** fine-tune `pyannote/segmentation-3.0` (VAD + overlapped speech detection
  + local diarization, powerset loss) on ViMix (`cocktail train-seg`).
- **System:** separate speech **only where speakers overlap**, with stream-to-speaker
  assignment from the diarization's solo context (`cocktail run --separation overlap`).
  The main ablation compares none / overlap / all separation and pretrained vs fine-tuned
  segmentation (`scripts/kaggle_ablation.sh`).

Progress and acceptance criteria: **CHECKPOINTS.md** (update it when a checkpoint passes).

## Communication
- Always answer the user **in Vietnamese**.
- The user gets flustered by environment/installation steps. Do the commands yourself,
  fix errors yourself, and report briefly. Ask before anything destructive or slow
  (> 10 min, large downloads).
- Prefer practical, product-oriented explanations; explain model internals in depth
  when asked.

## Where things run
| Where | What |
|---|---|
| This Windows laptop (`D:\cocktail-ASR\cocktail-asr`) | code edits, ViMix generation (CPU), small self-tests |
| Kaggle (Linux, T4/P100 GPU, weekly quota) | `train-seg`, `run` with real models, ablations |
| Lab GPU (maybe later) | optional: fine-tune ASR (PhoWhisper + LoRA) or separation |

Data and model caches stay on drive **D:** (drive C is crowded). `HF_HOME=D:\hf_cache`.

## Windows rules on this machine (important)
- **Smart App Control blocks unsigned executables and DLLs.** Consequences:
  - Never call `cocktail.exe` (pip launcher, unsigned). Use `.\cocktail.cmd <command>`
    or `.venv\Scripts\python.exe -m cocktail.cli <command>`.
  - Packages without a Windows wheel cannot be built from source (Cython DLLs get
    blocked). That is why `meeteval` is excluded on Windows in `pyproject.toml`;
    `cocktail eval` then uses a built-in cpWER and leaves ORC-WER empty.
  - Same reason: Windows pins `pandas<3` and `pyroomacoustics==0.7.7` (newer
    versions' DLLs are blocked). Test a new version with an import before unpinning.
  - Before adding a dependency, check it ships a `win_amd64` wheel for Python 3.12.
- Python: 3.12 in `.venv` inside the repo. Setup / self-test: double-click
  `CAI_DAT.bat` (runs `scripts/setup_windows.ps1`, log in `setup.log`).
- Do not rely on the VS Code terminal's auto-activated venv (`.venv-jupyter-general`
  belongs to another project).
- `train-seg` reads audio via pyannote 4 / torchcodec, which needs FFmpeg on Windows.
  Training is meant for Kaggle; a local failure there is acceptable.
- `scripts/*.sh` are for Kaggle (Linux) only.

## Code map
```
src/cocktail/cli.py              all commands (argparse); entry: python -m cocktail.cli
src/cocktail/data/manifest.py    prepare-manifest (vivos | folder | tsv) -> JSONL
src/cocktail/data/simulate.py    ViMix generator (multiprocessing, seed-reproducible)
src/cocktail/data/export_pyannote.py   database.yml (relative paths, Kaggle-friendly)
src/cocktail/train/segmentation.py     fine-tune pyannote segmentation (Lightning)
src/cocktail/pipeline/diarize.py       pyannote / oracle diarizer, overlap regions, turns
src/cocktail/pipeline/separate.py      SepFormer + solo-context stream assignment
src/cocktail/pipeline/asr.py           PhoWhisper (transformers) / faster-whisper / dummy
src/cocktail/pipeline/run.py           end-to-end run, writes txt/srt/rttm/seglst
src/cocktail/eval/evaluate.py          DER, DER@overlap, cpWER, ORC-WER, SI-SDRi by overlap bucket
src/cocktail/app.py                    Gradio demo (`cocktail demo`, --fake for laptop UI tests)
tests/make_dummy_corpus.py             fake tone "speech" for smoke tests
tests/oracle_separation_check.py       checks stream assignment with true sources
```

## Conventions
- 16 kHz mono everywhere (`cocktail.SAMPLE_RATE`).
- ViMix layout: `wav/`, `rttm/`, `seglst/`, `sources/`, `meta/{split}.jsonl`,
  `speakers.json`, `config.json`, `pyannote/`. Speakers are disjoint across splits.
- Reference/hypothesis transcripts use SegLST JSON (meeteval format).
- Every new command gets a smoke test runnable on CPU with fake data
  (`--diarizer oracle --separator identity --asr dummy`), then is added to the
  self-test in `scripts/setup_windows.ps1`.
- Not verified yet with real weights (no HF access where it was written): pyannote
  Community-1, segmentation-3.0 download, SepFormer, PhoWhisper. Expect small fixes on
  first real run; see CHECKPOINTS.md CP3.

## Notebook check (bắt buộc)
Trước khi báo một notebook là xong hoặc đưa người dùng upload lên Kaggle: chạy `python scripts/check_notebooks.py` và chỉ giao khi in ra OK.
