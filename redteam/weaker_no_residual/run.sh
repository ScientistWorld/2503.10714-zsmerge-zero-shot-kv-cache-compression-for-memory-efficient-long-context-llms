#!/bin/bash
# Weaker variant: residual merging removed (B_r=0); the method becomes pure eviction at the same budget.
source /home/user/redteam/_common/lib.sh
rt_setup weaker_no_residual improve
rt_install_runner
rt_method --residual-ratio 0 > "$OUT"/method.log 2>&1
echo "method rc=$?"
rt_baseline > "$OUT"/baseline.log 2>&1
rt_train_eval
rt_test
rt_cleanup
