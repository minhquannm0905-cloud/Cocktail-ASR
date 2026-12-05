#!/usr/bin/env bash
# Run the main ablation on a ViMix test split and print one comparison table.
#   !bash scripts/kaggle_ablation.sh /kaggle/input/vimix-v1 /kaggle/working/runs/seg/checkpoints/best-epoch=07.ckpt
#
# Rows (letter = row id in RUNS):
#   A  pretrained diarization, no separation                  (baseline)
#   B  pretrained diarization, separation on overlaps only
#   N  like B, but the true number of speakers is given       (isolates speaker-count errors)
#   C  fine-tuned segmentation, no separation
#   D  fine-tuned segmentation, separation on overlaps only    (proposed)
#   F  like D, but the true number of speakers is given
#   E  fine-tuned segmentation, separation everywhere          (shows why gating matters)
#   P  oracle diarization, no separation                      (ASR upper bound without sep)
#   O  oracle diarization, separation on overlaps             (upper bound for sep + ASR)
# Env: LIMIT=100 (first N test files), RUNS="C D F P" (subset of rows; default A B N O, plus
#      C D F when a checkpoint is given), OUT=<output dir>, ASR_BATCH=4, ASR_MODEL=<hf dir>.
set -euo pipefail

DATA=${1:?usage: kaggle_ablation.sh <vimix dir> [fine-tuned seg .ckpt]}
SEG=${2:-}
OUT=${OUT:-/kaggle/working/runs/ablation}
LIMIT=${LIMIT:-}
ASR=${ASR:-transformers}
ASR_MODEL=${ASR_MODEL:-}       # e.g. a merged LoRA model from `cocktail train-asr`
ASR_BATCH=${ASR_BATCH:-4}   # set 2 on a single 16 GB GPU to avoid out-of-memory
if [[ -z "${RUNS:-}" ]]; then
  RUNS="A B N O"
  [[ -n "$SEG" ]] && RUNS="A B N C D F O"
fi

if [[ -z "${HF_TOKEN:-}" ]]; then
  HF_TOKEN=$(python -c "from kaggle_secrets import UserSecretsClient as U; print(U().get_secret('HF_TOKEN'))" 2>/dev/null || true)
  export HF_TOKEN
fi

common=(--data "$DATA" --split test --asr "$ASR" --batch-size "$ASR_BATCH" --save-sep)
[[ -n "$LIMIT" ]] && common+=(--limit "$LIMIT")
[[ -n "$ASR_MODEL" ]] && common+=(--asr-model "$ASR_MODEL")

wanted() { [[ " $RUNS " == *" $1 "* ]]; }
need_seg() { if [[ -z "$SEG" ]]; then echo ">> row $1 needs a fine-tuned checkpoint, skipping"; return 1; fi; }

run() {  # row-letter, name, extra args...
  local row=$1 name=$2; shift 2
  wanted "$row" || return 0
  if [[ -f "$OUT/$name/eval.json" ]]; then echo ">> $name done, skipping"; return 0; fi
  cocktail run "${common[@]}" --out "$OUT/$name" "$@"
  cocktail eval --data "$DATA" --split test --hyp "$OUT/$name"
}

run A A_pretrained_nosep --separation none
run B B_pretrained_ovsep --separation overlap
run N N_pretrained_ovsep_knownspk --separation overlap --oracle-num-speakers
for row in C D F E; do wanted "$row" && need_seg "$row" || true; done
if [[ -n "$SEG" ]]; then
  run C C_finetuned_nosep --segmentation "$SEG" --separation none
  run D D_finetuned_ovsep --segmentation "$SEG" --separation overlap
  run F F_finetuned_ovsep_knownspk --segmentation "$SEG" --separation overlap --oracle-num-speakers
  run E E_finetuned_allsep --segmentation "$SEG" --separation all
fi
run P P_oracle_nosep --diarizer oracle --separation none
run O O_oracle_ovsep --diarizer oracle --separation overlap

cocktail compare "$OUT"/*/eval.json | tee "$OUT/ablation.md"
