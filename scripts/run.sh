#!/bin/bash
# Generate the final method/baseline artifacts, then score the visible
# train slice and held-out test slice.

set -euo pipefail

cd /home/user

mkdir -p outputs scoring
rm -f outputs/zsmerge_attention.json outputs/eviction_attention.json

RUN_EVAL=0 bash scripts/baseline.sh
RUN_EVAL=0 bash scripts/method.sh

bash scripts/evaluate_train.sh
bash scripts/evaluate_test.sh
