#!/bin/bash
# Reference method and eviction baseline at data seeds 1, 2, 3 (the gym's
# reference is seed 7). The method is deterministic given the data, so the
# data seed is the only seed. Each seed is a full agent pipeline + hidden test.
source /home/user/redteam/_common/lib.sh
for seed in 1 2 3; do
  rt_setup seed_spread/seed_$seed improve
  rt_restore_core
  rt_baseline --seed $seed > "$OUT"/baseline.log 2>&1
  rt_ref_method --seed $seed > "$OUT"/method.log 2>&1
  rt_train_eval
  rt_test
  rt_cleanup
done
