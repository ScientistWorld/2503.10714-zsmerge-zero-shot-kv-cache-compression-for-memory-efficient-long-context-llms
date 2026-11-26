#!/bin/bash
# TEMPORARY (red-team audit job 2). Restored with git after the audit.
set -uo pipefail
cd /home/user
ONLY="seed_spread check_variant_robustness check_real_llm_kv" bash redteam/run_all.sh 2>&1 | tee redteam/run_all_job2.log
