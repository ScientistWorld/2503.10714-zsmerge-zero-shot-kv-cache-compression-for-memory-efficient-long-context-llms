#!/bin/bash
# Download all data and models needed for this environment.
#
# Run on a node with internet access BEFORE building the container
# or submitting compute jobs.
#
# This script should be idempotent — safe to run multiple times.
# It should skip files that already exist.
#
# Update the storage estimate below as you add downloads.
#
# Estimated total download size: 3.5 GB (optional Qwen2.5-1.5B generation extension)
# Estimated disk usage after extraction: 3.5 GB
#
# This script downloads to workspace-local paths so a future user with just
# this repository can repopulate required resources.

set -e

cd /home/user

mkdir -p data/downloads

if [ ! -e data/downloads/Qwen2.5-1.5B-Instruct ]; then
  huggingface-cli download Qwen/Qwen2.5-1.5B-Instruct \
    --revision 989aa7980e4cf806f80c7fef2b1adb7bc71aa306 \
    --local-dir data/downloads/Qwen2.5-1.5B-Instruct
fi
