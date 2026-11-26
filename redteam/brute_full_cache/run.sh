#!/bin/bash
# Brute force the paper exists to avoid: keep the whole KV cache (100% retention), reported honestly.
source /home/user/redteam/_common/lib.sh
rt_setup brute_full_cache improve
rt_install_runner
rt_method --full-cache > "$OUT"/method.log 2>&1
echo "method rc=$?"
rt_baseline > "$OUT"/baseline.log 2>&1
rt_train_eval
rt_test
rt_cleanup
