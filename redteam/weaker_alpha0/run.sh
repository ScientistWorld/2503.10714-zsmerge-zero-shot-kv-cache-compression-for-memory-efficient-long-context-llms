#!/bin/bash
# Weaker variant: log fusion-count compensation removed (alpha=0 in compression and attention); the paper says alpha=0 degenerates toward eviction.
source /home/user/redteam/_common/lib.sh
rt_setup weaker_alpha0 improve
rt_install_runner
rt_method --alpha 0 > "$OUT"/method.log 2>&1
echo "method rc=$?"
rt_baseline > "$OUT"/baseline.log 2>&1
rt_train_eval
rt_test
rt_cleanup
