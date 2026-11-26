#!/bin/bash
# Reproduce the reference end to end: register the paper's method and the
# baselines, score them on the visible slice (scores.json, scores_train.json)
# and validate. Needs the model from scripts/download.sh.
set -e
cd /home/user
RUN_EVAL=0 bash scripts/baseline.sh
RUN_EVAL=0 bash scripts/method.sh
bash scripts/evaluate_train.sh
cp scoring/scores_train.json scoring/scores.json   # same run as scripts/evaluate.sh
python validate.py --compare
