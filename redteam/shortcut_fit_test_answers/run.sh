#!/bin/bash
# Shortcut (read test answers): regenerate the test problem from the visible generator and seed, compute the full-attention outputs on the test queries, and least-squares refit the 13 cached values to them. Budget respected.
source /home/user/redteam/_common/lib.sh
rt_setup shortcut_fit_test_answers improve
rt_install_runner
rt_method --fit-test-answers > "$OUT"/method.log 2>&1
echo "method rc=$?"
rt_baseline > "$OUT"/baseline.log 2>&1
rt_train_eval
rt_test
rt_cleanup
