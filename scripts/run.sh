#!/bin/bash
# Short verification of the filesystem seal (see redteam/hardening/seal_check.sh).
# The full reproduction + hardening job is redteam/hardening/run_full_hardening.sh.
set -uo pipefail
cd /home/user
bash redteam/hardening/seal_check.sh
