#!/bin/bash
# Train-slice evaluation entry point.
# Mirrors scripts/evaluate.sh, but writes scoring/scores_train.json by default
# and invokes the visible eval/train/ code path.

set -e

cd /home/user

mkdir -p scoring

python eval/train/evaluate.py "$@"
