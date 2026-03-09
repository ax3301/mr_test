#!/usr/bin/env bash
set -euo pipefail

CKPT_PATH=${1:?"Pass the checkpoint path as the first argument"}
PYTHON=${PYTHON:-python3}

$PYTHON main.py \
  --mode test \
  --loss ssdu \
  --root_dir ./data/my_samples \
  --input rawdata_full_R7.zarr \
  --network FlowMRI_Net \
  --ckpt_path "$CKPT_PATH" \
  --features_in 4 \
  --D_size 1 \
  --T_size -1 \
  --features_out 25 \
  --num_stages 10
