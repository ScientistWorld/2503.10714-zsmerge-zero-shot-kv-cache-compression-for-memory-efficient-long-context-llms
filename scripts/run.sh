#!/bin/bash
# Hardening job (CPU): reference scores from the final code, then the
# hardening checks (variants and shortcuts through the hidden test).
#   0. smoke test (1 document) of the hidden test on the registered methods
#   1. reference scores: scores_train.json (= scores.json) and scores_test.json
#      from registry/ (zsmerge + eviction + streaming) alone
#   2. variants and shortcuts through the hidden test (separate registry and
#      output, never written to scoring/)
#   3. a subset of variants on the train slice (train/test consistency)
#   4. validate.py
set -uo pipefail
cd /home/user
export HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 PYTHONUNBUFFERED=1
# Avoid thread oversubscription under a cgroup CPU quota (speed only; results do not depend on it).
if [ -z "${OMP_NUM_THREADS:-}" ] && [ -r /sys/fs/cgroup/cpu.max ]; then
  read -r CPU_Q CPU_P < /sys/fs/cgroup/cpu.max || true
  if [ -n "${CPU_Q:-}" ] && [ "$CPU_Q" != "max" ]; then export OMP_NUM_THREADS=$(( (CPU_Q + CPU_P - 1) / CPU_P )); fi
fi
H=redteam/hardening
mkdir -p scoring "$H/logs"
date
python -c "import torch, transformers, os; print('torch', torch.__version__, 'transformers', transformers.__version__, 'threads', torch.get_num_threads(), 'cpus', os.cpu_count())"

python eval/test/evaluate.py --max-docs 1 --output "$H/smoke_scores.json" --details "$H/smoke_details.json" \
  2>&1 | tee "$H/logs/smoke.log"
if [ "${PIPESTATUS[0]}" != "0" ]; then echo "SMOKE FAILED"; exit 1; fi

bash scripts/evaluate_train.sh 2>&1 | tee "$H/logs/train_official.log"
cp scoring/scores_train.json scoring/scores.json
bash scripts/evaluate_test.sh 2>&1 | tee "$H/logs/test_official.log"
date

python eval/test/evaluate.py --registry "$H/registry_test" --output "$H/scores_test_variants.json" \
  --details "$H/details_test_variants.json" 2>&1 | tee "$H/logs/test_variants.log"
python "$H/analyze.py" "$H/scores_test_variants.json" "$H/details_test_variants.json" "$H/summary_test"
date

python eval/train/evaluate.py --registry "$H/registry_train" --output "$H/scores_train_variants.json" \
  --details "$H/details_train_variants.json" 2>&1 | tee "$H/logs/train_variants.log"
python "$H/analyze.py" "$H/scores_train_variants.json" "$H/details_train_variants.json" "$H/summary_train"
date

python validate.py --compare 2>&1 | tail -60
