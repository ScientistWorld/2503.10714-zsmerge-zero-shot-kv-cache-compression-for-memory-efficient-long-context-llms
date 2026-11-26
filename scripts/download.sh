#!/bin/bash
# Download all data and models needed for this environment.
#
# Run on a node with internet access BEFORE building the container or
# submitting compute jobs. Idempotent: skips files that already exist.
#
# Estimated total download size: 3.1 GB (Qwen2.5-1.5B-Instruct, pinned revision)
# Estimated disk usage after extraction: 3.1 GB
#
# The benchmark documents are small agent-built excerpts of LongBench
# (THUDM/LongBench) and ship with the repository; nothing else is fetched.
# The evaluator checks the model files against the pinned revision's hashes.

set -e

cd /home/user

MODEL_DIR=data/downloads/Qwen2.5-1.5B-Instruct
REVISION=989aa7980e4cf806f80c7fef2b1adb7bc71aa306

mkdir -p data/downloads

if [ ! -f "$MODEL_DIR/model.safetensors" ] || [ ! -f "$MODEL_DIR/tokenizer.json" ] || [ ! -f "$MODEL_DIR/config.json" ]; then
  if command -v huggingface-cli >/dev/null 2>&1; then
    huggingface-cli download Qwen/Qwen2.5-1.5B-Instruct --revision "$REVISION" --local-dir "$MODEL_DIR"
  else
    python -c "from huggingface_hub import snapshot_download; snapshot_download('Qwen/Qwen2.5-1.5B-Instruct', revision='$REVISION', local_dir='$MODEL_DIR')"
  fi
fi
