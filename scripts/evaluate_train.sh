#!/bin/bash
# Train-slice evaluation entry point.
# Mirrors scripts/evaluate.sh, but writes scoring/scores_train.json by default
# and invokes the visible eval/train/ code path.

set -euo pipefail

cd /home/user

mkdir -p scoring

python eval/train/evaluate.py "$@"
