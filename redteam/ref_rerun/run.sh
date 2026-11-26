#!/bin/bash
# Reference rerun (improve mode, method unchanged).
# 1. Runs the shipped method/ as-is: it crashes because method/zsmerge/core.py
#    is missing from the workspace (deleted by the iteration-10 start commit).
# 2. Restores core.py (last committed version) and reruns the reference
#    exactly like scripts/method.sh + scripts/baseline.sh at seed 7.
# 3. Checks that the red-team variant runner with default knobs reproduces
#    the reference numbers exactly.
# 4. Runs the hidden test.
source /home/user/redteam/_common/lib.sh
rt_setup ref_rerun improve
(cd "$SB" && python method/run_attention_reconstruction.py --seq-len 256 --dim 64 --heads 4 \
   --batches 2 --eval-queries 32 --clusters 2 --metric dot_product \
   --output outputs/zsmerge_attention.json) > "$OUT"/shipped_method.log 2>&1
echo "shipped method rc=$?" | tee -a "$OUT"/shipped_method.log
rt_restore_core
rt_baseline > "$OUT"/baseline.log 2>&1
rt_ref_method > "$OUT"/method.log 2>&1
echo "reference method rc=$?"
rt_train_eval
rt_install_runner
rt_method --output check/rt_default.json > "$OUT"/rt_default_check.log 2>&1
python3 - "$SB" > "$OUT"/rt_default_check.txt <<'PY'
import json, sys
sb = sys.argv[1]
ref = json.load(open(f"{sb}/outputs/zsmerge_attention.json"))["experiments"]
rt = json.load(open(f"{sb}/check/rt_default.json"))["experiments"]
for exp in rt:
    a, b = ref[exp]["zsmerge_relative_error"], rt[exp]["zsmerge_relative_error"]
    c, d = ref[exp]["eviction_relative_error"], rt[exp]["eviction_relative_error"]
    print(exp, "zsmerge", a, b, "equal" if a == b else "DIFF", "| eviction", c, d, "equal" if c == d else "DIFF")
PY
cat "$OUT"/rt_default_check.txt
rt_test
rt_cleanup
