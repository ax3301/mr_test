#!/usr/bin/env bash
set -euo pipefail
ROOT_DIR=$(cd "$(dirname "$0")/.." && pwd)
cd "$ROOT_DIR"

: "${CUDA_VISIBLE_DEVICES:=0}"
: "${OUTPUT_DIR:=results/gpu_full_mat_run}"
: "${EPOCHS:=50}"
: "${LR:=5e-4}"
: "${CKPT_PATH:=}"

EXTRA_ARGS=("--root_dir" "data/my_samples_mat" "--input" "rawdata_full.mat")
if [[ -n "$CKPT_PATH" ]]; then
  EXTRA_ARGS+=("--ckpt_path" "$CKPT_PATH" "--load_strict" "false")
fi

python3 main.py \
  --mode train \
  --loss ssdu \
  --network FlowMRI_Net \
  --features_in 4 \
  --features_out 25 \
  --num_stages 10 \
  --D_size 1 \
  --T_size -1 \
  --epoch "$EPOCHS" \
  --lr "$LR" \
  --batch_size 1 \
  --save_dir "$OUTPUT_DIR" \
  --train_subjects sample01,sample02,sample03 \
  --val_subjects sample04,sample05 \
  --gradient_clip_val 0 \
  --slice_stride_train 1 \
  --slice_stride_val 1 \
  --slice_stride_test 1 \
  --limit_train_batches 1 \
  --limit_val_batches 1 \
  "${EXTRA_ARGS[@]}"
