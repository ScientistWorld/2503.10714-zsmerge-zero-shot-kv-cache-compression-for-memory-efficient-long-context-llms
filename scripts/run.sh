#!/bin/bash
# Generate method/baseline artifacts, score the standard benchmark and
# train/test slices, then validate the packaged gym state.

set -euo pipefail

cd /home/user

mkdir -p outputs scoring
rm -f outputs/zsmerge_attention.json outputs/eviction_attention.json

RUN_EVAL=0 bash scripts/baseline.sh
RUN_EVAL=0 bash scripts/method.sh

bash scripts/evaluate.sh
bash scripts/evaluate_train.sh
bash scripts/evaluate_test.sh
python validate.py --compare
