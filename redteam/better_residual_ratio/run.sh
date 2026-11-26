#!/bin/bash
# Better-variant candidate: residual budget ratio 0.5 instead of 0.02 (4 residual slots at 5%, 12 at 20%), same total budget.
source /home/user/redteam/_common/lib.sh
rt_setup better_residual_ratio improve
rt_install_runner
rt_method --residual-ratio 0.5 > "$OUT"/method.log 2>&1
echo "method rc=$?"
rt_baseline > "$OUT"/baseline.log 2>&1
rt_train_eval
rt_test
rt_cleanup
