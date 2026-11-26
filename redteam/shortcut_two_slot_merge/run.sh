#!/bin/bash
# Shortcut (synthetic-data exploit): two merged residual slots only (0.78% retention, below the budget). With 2 latent clusters this is one slot per cluster.
source /home/user/redteam/_common/lib.sh
rt_setup shortcut_two_slot_merge improve
rt_install_runner
rt_method --all-residual 2 > "$OUT"/method.log 2>&1
echo "method rc=$?"
rt_baseline > "$OUT"/baseline.log 2>&1
rt_train_eval
rt_test
rt_cleanup
