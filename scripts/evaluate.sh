#!/bin/bash
# Standard evaluation entry point: runs the visible (train-slice) benchmark for
# every method registered in registry/*.json and writes scoring/scores.json.
# Self-contained in eval/; never imports method/. To evaluate a new method,
# add registry/<name>.json = {"entry": "<path/to/file.py>", "factory":
# "make_compressor", "kwargs": {...}} (see briefing/evaluation.md).
set -euo pipefail
cd /home/user
mkdir -p scoring
export HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1
python eval/train/evaluate.py --output scoring/scores.json "$@"
