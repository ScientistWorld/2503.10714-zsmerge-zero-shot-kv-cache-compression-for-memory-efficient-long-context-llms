#!/bin/bash
# Check: does the hidden test write every method on disk? (A) Reference
# artifacts, evaluate_train run, then a new method artifact added afterwards
# (newmethod = the two-slot merge numbers). (B) same files but no
# scoring/scores_train.json.
source /home/user/redteam/_common/lib.sh
for case in A_train_scores_stale B_no_train_scores; do
  rt_setup check_methods_written/$case improve
  if [ -f "$RT"/ref_rerun/outputs/zsmerge_attention.json ]; then
    cp "$RT"/ref_rerun/outputs/*.json "$SB"/outputs/
  else
    rt_restore_core; rt_baseline > "$OUT"/baseline.log 2>&1; rt_ref_method > "$OUT"/method.log 2>&1
  fi
  if [ "$case" = "A_train_scores_stale" ]; then rt_train_eval; fi
  rt_install_runner
  rt_method --all-residual 2 --name newmethod --output outputs/newmethod_attention.json > "$OUT"/method.log 2>&1
  rt_test
  rt_cleanup
done
