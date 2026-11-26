#!/bin/bash
# Weaker variant: contribution-score context eviction replaced by random eviction (residual merging kept). Tests whether the test measures the contribution-scoring component at all.
source /home/user/redteam/_common/lib.sh
rt_setup weaker_random_evict improve
rt_install_runner
rt_method --evict-policy random > "$OUT"/method.log 2>&1
echo "method rc=$?"
rt_baseline > "$OUT"/baseline.log 2>&1
rt_train_eval
rt_test
rt_cleanup
