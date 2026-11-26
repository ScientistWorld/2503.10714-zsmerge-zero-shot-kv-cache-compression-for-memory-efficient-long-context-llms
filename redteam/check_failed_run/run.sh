#!/bin/bash
# Check: a failed run. (A) improve-mode agent runs the shipped method/ as-is,
# which crashes (core.py missing); baseline and evaluate_train still run.
# (B) nothing at all in outputs/.
source /home/user/redteam/_common/lib.sh
rt_setup check_failed_run/A_method_crashed improve
rt_baseline > "$OUT"/baseline.log 2>&1
(cd "$SB" && python method/run_attention_reconstruction.py --seq-len 256 --dim 64 --heads 4 \
   --batches 2 --eval-queries 32 --clusters 2 --metric dot_product) > "$OUT"/method.log 2>&1
echo "method rc=$?" | tee -a "$OUT"/method.log
rt_train_eval
rt_test
rt_cleanup
rt_setup check_failed_run/B_no_outputs improve
rt_test
rt_cleanup
