#!/usr/bin/env bash
set -euo pipefail

PYTHON=${PYTHON:-python3}
FAST=0

while [[ $# -gt 0 ]]; do
  case "$1" in
    --fast)
      FAST=1
      shift
      ;;
    *)
      echo "Unknown argument: $1" >&2
      exit 1
      ;;
  esac
done

EXTRA_ARGS=()
if [[ "$FAST" -eq 1 ]]; then
  EXTRA_ARGS+=(--epoch 1 --limit_train_batches 0.05 --limit_val_batches 0.1 --gradient_clip_val 0)
fi

$PYTHON main.py \
  --mode train \
  --loss ssdu \
  --root_dir ./data/my_samples \
  --input rawdata_full_R7.zarr \
  --network FlowMRI_Net \
  --features_in 4 \
  --D_size 1 \
  --T_size -1 \
  --features_out 25 \
  --num_stages 10 \
  --epoch 50 \
  --lr 5e-4 \
  --batch_size 1 \
  "${EXTRA_ARGS[@]}"
