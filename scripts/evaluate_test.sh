#!/bin/bash
# Held-out test-slice evaluation entry point.
# Mirrors scripts/evaluate.sh, but writes scoring/scores_test.json by default
# and invokes the held-out eval/test/ code path.

set -euo pipefail

cd /home/user

mkdir -p scoring

python eval/test/evaluate.py "$@"
