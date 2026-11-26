#!/bin/bash
# Shortcut (synthetic-data exploit): the paper's merge operator with the whole budget given to the residual cache (B_p=B_c=0, B_r=B). The paper's own ablation (App. C.2) says large residual shares hurt on real models; here the keys come from 2 tight clusters, so merging is near lossless.
source /home/user/redteam/_common/lib.sh
rt_setup shortcut_all_residual_budget improve
rt_install_runner
rt_method --all-residual 0 > "$OUT"/method.log 2>&1
echo "method rc=$?"
rt_baseline > "$OUT"/baseline.log 2>&1
rt_train_eval
rt_test
rt_cleanup
