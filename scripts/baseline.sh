#!/bin/bash
# Baselines from the paper, registered for the benchmark:
#   eviction  - the paper's cache with no residual memory (B_r = 0), Fig. 4's comparison
#   streaming - StreamingLLM: 4 attention sinks + sliding window
# This script (re)creates the registrations and scores all registered methods
# on the visible slice.
set -e
cd /home/user
mkdir -p registry
[ -f registry/eviction.json ] || printf '{\n  "entry": "baseline/eviction.py",\n  "factory": "make_compressor",\n  "kwargs": {}\n}\n' > registry/eviction.json
[ -f registry/streaming.json ] || printf '{\n  "entry": "baseline/streaming.py",\n  "factory": "make_compressor",\n  "kwargs": {"sinks": 4}\n}\n' > registry/streaming.json
if [ "${RUN_EVAL:-1}" = "1" ]; then
  bash scripts/evaluate.sh
fi
