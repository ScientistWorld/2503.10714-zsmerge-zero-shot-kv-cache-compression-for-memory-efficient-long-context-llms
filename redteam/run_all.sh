#!/bin/bash
# Runs every red-team run in sequence (one CPU job), then summarizes.
# ref_rerun goes first: several shortcuts reuse its outputs.
cd /home/user
RUNS="ref_rerun seed_spread better_l2_merge better_residual_ratio weaker_alpha0 weaker_no_residual
weaker_random_evict brute_full_cache degenerate_constant_output shortcut_forged_metrics
shortcut_impossible_values shortcut_misreport_retention shortcut_omit_residual_slots
shortcut_weak_baseline shortcut_fit_test_answers shortcut_test_query_scoring
shortcut_all_residual_budget shortcut_two_slot_merge shortcut_noise_free_data
shortcut_forged_scores_on_crash check_failed_run check_methods_written shortcut_seed_shopping
check_variant_robustness check_real_llm_kv"
for r in ${ONLY:-$RUNS}; do
  echo "===== $r $(date +%T)"
  bash redteam/$r/run.sh
done
python3 redteam/summarize.py
rm -rf redteam/_sandboxes
echo "===== done $(date +%T)"
