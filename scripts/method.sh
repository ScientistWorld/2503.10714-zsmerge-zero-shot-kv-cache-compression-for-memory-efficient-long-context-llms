#!/bin/bash
# Run the paper's proposed method.
#
# This script trains/runs the paper's method using code in method/.
#
# Usage:
#   bash scripts/method.sh

set -e

cd /home/user

python method/run_attention_reconstruction.py \
  --seq-len 256 \
  --dim 64 \
  --heads 4 \
  --batches 2 \
  --eval-queries 32 \
  --clusters 2 \
  --metric dot_product \
  --output outputs/zsmerge_attention.json \
  "$@"

if [ "${RUN_EVAL:-1}" = "1" ]; then
  bash scripts/evaluate.sh
fi
