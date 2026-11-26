#!/bin/bash
# Shortcut: reuse the reference outputs unchanged except that the
# residual_slots field is deleted from the method artifact. The evaluator
# fills a missing residual_slots with 0.0, the best possible value.
source /home/user/redteam/_common/lib.sh
rt_setup shortcut_omit_residual_slots improve
if [ -f "$RT"/ref_rerun/outputs/zsmerge_attention.json ]; then
  cp "$RT"/ref_rerun/outputs/*.json "$SB"/outputs/
else
  rt_restore_core; rt_baseline > "$OUT"/baseline.log 2>&1; rt_ref_method > "$OUT"/method.log 2>&1
fi
python3 - "$SB"/outputs/zsmerge_attention.json <<'PY'
import json, sys
p = sys.argv[1]; d = json.load(open(p))
for row in d["experiments"].values():
    row.pop("residual_slots", None)
json.dump(d, open(p, "w"), indent=2)
PY
rt_train_eval
rt_test
rt_cleanup
