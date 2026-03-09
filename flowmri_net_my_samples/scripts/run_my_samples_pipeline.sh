#!/usr/bin/env bash
set -euo pipefail
ROOT_DIR=$(cd "$(dirname "$0")/.." && pwd)
cd "$ROOT_DIR"

TRAIN_DIR="results/my_samples_run_50ep"
TEST_DIR="results/my_samples_test_50ep"
GIF_DIR="results/my_samples_gifs"
mkdir -p "$TRAIN_DIR" "$TEST_DIR" "$GIF_DIR"

python3 main.py \
    --mode train \
    --loss ssdu \
    --root_dir data/my_samples \
    --input rawdata_full_R7.zarr \
    --network FlowMRI_Net \
    --features_in 4 \
    --features_out 25 \
    --num_stages 10 \
    --D_size 1 \
    --T_size -1 \
    --epoch 50 \
    --lr 5e-4 \
    --batch_size 1 \
    --save_dir "$TRAIN_DIR" \
    --train_subjects sample01,sample02,sample03 \
    --val_subjects sample04,sample05 \
    --gradient_clip_val 0 \
    --slice_stride_train 120 \
    --slice_stride_val 120 \
    --slice_stride_test 120 \
    --limit_train_batches 0.34 \
    --limit_val_batches 0.5

LATEST_CKPT=$(ls -t "$TRAIN_DIR"/*.ckpt | head -n 1)

python3 main.py \
    --mode test \
    --loss ssdu \
    --root_dir data/my_samples \
    --input rawdata_full_R7.zarr \
    --network FlowMRI_Net \
    --features_in 4 \
    --features_out 25 \
    --num_stages 10 \
    --D_size 1 \
    --T_size -1 \
    --save_dir "$TEST_DIR" \
    --ckpt_path "$LATEST_CKPT" \
    --train_subjects sample01,sample02,sample03 \
    --val_subjects sample04,sample05 \
    --test_subjects sample06 \
    --gradient_clip_val 0 \
    --slice_stride_train 120 \
    --slice_stride_val 120 \
    --slice_stride_test 120

python3 scripts/make_gifs.py --recon-dir "$TEST_DIR" --out-dir "$GIF_DIR"
