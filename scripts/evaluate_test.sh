#!/bin/bash
# Hidden test slice. No arguments needed: scores every method registered in
# registry/*.json on held-out documents (eval/test/) and writes
# scoring/scores_test.json. The evaluator runs each method itself (prefill +
# decode steps in a separate process) and computes every number; it never
# reads a number a method wrote. Needs the model from scripts/download.sh.
set -euo pipefail
cd /home/user
mkdir -p scoring
rm -f scoring/scores_test.json
export HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1
python eval/test/evaluate.py "$@"
