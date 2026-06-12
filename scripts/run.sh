#!/bin/bash
# Example job script submitted via the end-of-turn YAML block.
#
# This runs inside the compute container with:
#   - Your workspace mounted at /home/user
#   - GPU(s) available
#   - No internet access
#
# Make sure all data, code, and dependencies are already in the
# workspace or baked into the container before submitting.

set -e

cd /home/user

mkdir -p outputs scoring
rm -f outputs/zsmerge_attention.json outputs/eviction_attention.json

python method/run_attention_reconstruction.py \
  --seq-len 512 \
  --dim 64 \
  --heads 8 \
  --batches 4 \
  --eval-queries 64 \
  --output outputs/zsmerge_attention.json

python baseline/run_attention_eviction.py \
  --seq-len 512 \
  --dim 64 \
  --heads 8 \
  --batches 4 \
  --eval-queries 64 \
  --output outputs/eviction_attention.json

bash scripts/evaluate.sh --experiments attention_reconstruction_20pct,attention_reconstruction_10pct,attention_reconstruction_5pct
python validate.py --compare
