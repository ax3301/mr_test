#!/usr/bin/env bash
set -euo pipefail
ROOT_DIR=$(cd "$(dirname "$0")/.." && pwd)
cd "$ROOT_DIR"

SAVE_DIR="results/supervised_flowvn_full_50ep"
LOG_FILE="$SAVE_DIR/train.log"
mkdir -p "$SAVE_DIR"

echo "================================================="
echo " Supervised FlowVN Training - 50 epochs"
echo " Save dir : $SAVE_DIR"
echo " Log file : $LOG_FILE"
echo " Started  : $(date)"
echo "================================================="

python3 main.py \
    --mode            train \
    --loss            supervised \
    --root_dir        data/my_samples_supervised \
    --input           rawdata_full_R10.zarr \
    --network         FlowVN \
    --features_in     1 \
    --features_out    24 \
    --D_size          15 \
    --T_size          -1 \
    --num_stages      10 \
    --kernel_size     5 \
    --epoch           50 \
    --lr              5e-05 \
    --batch_size      1 \
    --save_dir        "$SAVE_DIR" \
    --train_subjects  sample01,sample02,sample03 \
    --val_subjects    sample04,sample05 \
    --test_subjects   sample06 \
    --gradient_clip_val 1.0 \
    --slice_stride_train 1 \
    --slice_stride_val   1 \
    --slice_stride_test  1 \
    --limit_train_batches 1.0 \
    --limit_val_batches   1.0 \
    2>&1 | tee "$LOG_FILE"

echo "================================================="
echo " Training finished: $(date)"
echo "================================================="
