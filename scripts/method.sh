#!/bin/bash
# Run the paper's proposed method.
#
# This script trains/runs the paper's method using code in method/.
#
# Usage:
#   bash scripts/method.sh

set -e

cd /home/user

python method/run_attention_reconstruction.py --output outputs/zsmerge_attention.json "$@"
bash scripts/evaluate.sh
