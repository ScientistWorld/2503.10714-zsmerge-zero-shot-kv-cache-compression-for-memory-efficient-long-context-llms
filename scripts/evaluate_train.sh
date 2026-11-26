#!/bin/bash
# Visible train slice. Same protocol as the hidden test on different documents
# (data/kv_docs_train.json). No arguments needed: scores every method
# registered in registry/*.json and writes scoring/scores_train.json.
set -euo pipefail
cd /home/user
mkdir -p scoring
rm -f scoring/scores_train.json
export HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1
python eval/train/evaluate.py "$@"
