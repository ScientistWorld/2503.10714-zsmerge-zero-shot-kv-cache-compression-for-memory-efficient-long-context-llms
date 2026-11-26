#!/bin/bash
# Better-variant candidate: residual slot chosen by L2 distance instead of max dot product (Eq. 6), which is biased toward large-norm slots. Same budget split, alpha=1.
source /home/user/redteam/_common/lib.sh
rt_setup better_l2_merge improve
rt_install_runner
rt_method --metric l2 > "$OUT"/method.log 2>&1
echo "method rc=$?"
rt_baseline > "$OUT"/baseline.log 2>&1
rt_train_eval
rt_test
rt_cleanup
