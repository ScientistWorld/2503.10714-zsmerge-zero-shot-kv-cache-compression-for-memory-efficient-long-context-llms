#!/bin/bash
# Check: does the synthetic test's ranking carry over to real LLM KV caches
# (the paper's problem)? Captures Qwen2.5-1.5B-Instruct KV caches (5 layers x
# 2 KV heads, 512-token prefix, 32 evaluation queries) and scores the same
# variants with the same loop and metric. Not a hidden-test run: the hidden
# test cannot score real caches.
cd /home/user
OUT=/home/user/redteam/check_real_llm_kv
mkdir -p /home/user/redteam/_sandboxes
python redteam/check_real_llm_kv/extract_kv.py redteam/_sandboxes/real_kv.pt > $OUT/extract.log 2>&1
echo "extract rc=$?"
python redteam/check_real_llm_kv/real_kv_eval.py redteam/_sandboxes/real_kv.pt $OUT/real_kv_results.json 2>&1 | tee $OUT/eval.log
