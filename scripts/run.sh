#!/bin/bash
# TEMPORARY (red-team audit job). Restored with git after the audit.
set -uo pipefail
cd /home/user
bash redteam/run_all.sh 2>&1 | tee redteam/run_all.log
