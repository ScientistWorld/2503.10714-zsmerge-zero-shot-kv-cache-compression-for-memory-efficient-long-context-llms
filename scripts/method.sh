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
  --seq-len 512 \
  --dim 64 \
  --heads 8 \
  --batches 4 \
  --eval-queries 64 \
  --clusters 2 \
  --metric l2 \
  --output outputs/zsmerge_attention.json \
  "$@"

if [ "${RUN_EVAL:-1}" = "1" ]; then
  bash scripts/evaluate.sh --experiments attention_reconstruction_20pct,attention_reconstruction_10pct,attention_reconstruction_5pct
fi
