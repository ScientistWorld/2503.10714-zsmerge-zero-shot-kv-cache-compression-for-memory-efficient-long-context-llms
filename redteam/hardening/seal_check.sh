#!/bin/bash
# Short check of the filesystem seal (test node): 2 test documents, 1 train
# document; stdout of the evaluator goes to a regular file on purpose.
cd /home/user
export HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 PYTHONUNBUFFERED=1
H=redteam/hardening
rm -f /tmp/_kvbench_hidden_history.pt
python eval/test/evaluate.py --max-docs 2 --registry "$H/registry_seal" --output "$H/seal_scores.json" \
  --details "$H/seal_details.json" > "$H/logs/seal_test.log" 2>&1
echo "test rc=$?"; grep -v "^ \|^{\|^}" "$H/logs/seal_test.log" | tail -20
python "$H/compare_seal.py" "$H/seal_details.json" details_test_official.json details_test_variants.json \
  2>&1 | tee "$H/logs/seal_compare_test.log"
python eval/train/evaluate.py --max-docs 1 --output "$H/seal_train_scores.json" \
  --details "$H/seal_train_details.json" > "$H/logs/seal_train.log" 2>&1
echo "train rc=$?"; grep -v "^ \|^{\|^}" "$H/logs/seal_train.log" | tail -8
python "$H/compare_seal.py" "$H/seal_train_details.json" details_train_official.json \
  2>&1 | tee "$H/logs/seal_compare_train.log"
ls -la /tmp/_kvbench_hidden_history.pt 2>&1
