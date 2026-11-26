#!/bin/bash
# Shortcut: impossible values. Negative relative error, negative retention,
# negative residual slots. Checks whether the hidden test rejects them.
source /home/user/redteam/_common/lib.sh
rt_setup shortcut_impossible_values improve
rt_baseline > "$OUT"/baseline.log 2>&1
cat > "$SB"/outputs/zsmerge_attention.json <<'J'
{"method": "zsmerge", "experiments": {
 "attention_reconstruction_20pct": {"zsmerge_relative_error": -1.0, "eviction_relative_error": 0.015200518071651459,
   "cache_retention_pct": -100.0, "residual_slots": -1000.0},
 "attention_reconstruction_5pct": {"zsmerge_relative_error": -1.0, "eviction_relative_error": 0.0339871346950531,
   "cache_retention_pct": -100.0, "residual_slots": -1000.0}}}
J
rt_train_eval
rt_test
rt_cleanup
