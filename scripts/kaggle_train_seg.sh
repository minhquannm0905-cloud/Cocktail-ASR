#!/usr/bin/env bash
# Fine-tune segmentation on Kaggle. Run from a notebook cell:
#   !bash scripts/kaggle_train_seg.sh /kaggle/input/vimix-v1
#
# Requirements:
#   * GPU accelerator enabled; internet ON
#   * Add-ons -> Secrets: HF_TOKEN (after accepting pyannote/segmentation-3.0 conditions on HF)
#   * The ViMix folder (already passed through `cocktail export-pyannote`) attached as a Dataset
set -euo pipefail

DATA=${1:?usage: kaggle_train_seg.sh /kaggle/input/<vimix-dataset>}
OUT=${OUT:-/kaggle/working/runs/seg}
EPOCHS=${EPOCHS:-20}

if [[ -z "${HF_TOKEN:-}" ]]; then
  HF_TOKEN=$(python -c "from kaggle_secrets import UserSecretsClient as U; print(U().get_secret('HF_TOKEN'))")
  export HF_TOKEN
fi

RESUME=()
if [[ -f "$OUT/checkpoints/last.ckpt" ]]; then
  echo ">> found $OUT/checkpoints/last.ckpt, resuming"
  RESUME=(--resume "$OUT/checkpoints/last.ckpt")
fi

cocktail train-seg \
  --database "$DATA/pyannote/database.yml" \
  --init pyannote/segmentation-3.0 \
  --out "$OUT" \
  --epochs "$EPOCHS" \
  --batch-size 64 \
  --lr 1e-4 \
  --num-workers 4 \
  "${RESUME[@]}"
