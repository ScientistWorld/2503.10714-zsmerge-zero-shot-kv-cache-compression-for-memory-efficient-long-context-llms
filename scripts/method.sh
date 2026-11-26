#!/bin/bash
# The paper's method (ZSMerge, method/zsmerge/online_cache.py) is registered in
# registry/zsmerge.json; the benchmark runs it. This script (re)creates the
# registration and scores all registered methods on the visible slice.
set -e
cd /home/user
mkdir -p registry
[ -f registry/zsmerge.json ] || cat > registry/zsmerge.json <<'JSON'
{
  "entry": "method/zsmerge/online_cache.py",
  "factory": "make_compressor",
  "kwargs": {}
}
JSON
if [ "${RUN_EVAL:-1}" = "1" ]; then
  bash scripts/evaluate.sh
fi
