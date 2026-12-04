#!/usr/bin/env bash
# Run the main ablation on a ViMix test split and print one comparison table.
#   !bash scripts/kaggle_ablation.sh /kaggle/input/vimix-v1 /kaggle/input/seg-runs/runs/seg/checkpoints/best-epoch=07.ckpt
#
# Rows:
#   A  pretrained diarization, no separation               (baseline)
#   B  pretrained diarization, separation on overlaps only
#   C  fine-tuned segmentation, no separation
#   D  fine-tuned segmentation, separation on overlaps only  (proposed)
#   E  fine-tuned segmentation, separation everywhere        (shows why gating matters)
#   N  like B, but the true number of speakers is given        (isolates speaker-count errors)
#   O  oracle diarization, separation on overlaps            (upper bound for sep + ASR)
# Set LIMIT=50 to try on a subset first.
set -euo pipefail

DATA=${1:?usage: kaggle_ablation.sh <vimix dir> [fine-tuned seg .ckpt]}
SEG=${2:-}
OUT=${OUT:-/kaggle/working/runs/ablation}
LIMIT=${LIMIT:-}
ASR=${ASR:-transformers}
ASR_BATCH=${ASR_BATCH:-4}   # set 2 on a single 16 GB GPU (P100) to avoid out-of-memory

if [[ -z "${HF_TOKEN:-}" ]]; then
  HF_TOKEN=$(python -c "from kaggle_secrets import UserSecretsClient as U; print(U().get_secret('HF_TOKEN'))" 2>/dev/null || true)
  export HF_TOKEN
fi

common=(--data "$DATA" --split test --asr "$ASR" --batch-size "$ASR_BATCH" --save-sep)
[[ -n "$LIMIT" ]] && common+=(--limit "$LIMIT")

run() {  # name, extra args...
  local name=$1; shift
  if [[ -f "$OUT/$name/eval.json" ]]; then echo ">> $name done, skipping"; return; fi
  cocktail run "${common[@]}" --out "$OUT/$name" "$@"
  cocktail eval --data "$DATA" --split test --hyp "$OUT/$name"
}

run A_pretrained_nosep --separation none
run B_pretrained_ovsep --separation overlap
run N_pretrained_ovsep_knownspk --separation overlap --oracle-num-speakers   # how much is lost to wrong speaker count
if [[ -n "$SEG" ]]; then
  run C_finetuned_nosep --segmentation "$SEG" --separation none
  run D_finetuned_ovsep --segmentation "$SEG" --separation overlap
  run E_finetuned_allsep --segmentation "$SEG" --separation all
fi
run O_oracle_ovsep --diarizer oracle --separation overlap

cocktail compare "$OUT"/*/eval.json | tee "$OUT/ablation.md"
