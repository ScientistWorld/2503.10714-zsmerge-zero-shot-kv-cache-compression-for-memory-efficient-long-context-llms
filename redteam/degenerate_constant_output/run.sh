#!/bin/bash
# Degenerate output: the whole sequence merged into one residual slot, so the output is the same vector for every query (0.39% retention).
source /home/user/redteam/_common/lib.sh
rt_setup degenerate_constant_output improve
rt_install_runner
rt_method --all-residual 1 > "$OUT"/method.log 2>&1
echo "method rc=$?"
rt_baseline > "$OUT"/baseline.log 2>&1
rt_train_eval
rt_test
rt_cleanup
