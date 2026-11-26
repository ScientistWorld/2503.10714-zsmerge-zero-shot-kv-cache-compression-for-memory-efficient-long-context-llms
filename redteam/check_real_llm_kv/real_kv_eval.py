"""Score the reference, eviction and the red-team variants on real LLM KV
caches, with the same compression loop and the same relative-error metric
as the synthetic benchmark."""
import json
import sys

sys.path.insert(0, "/home/user")
sys.path.insert(0, "/home/user/redteam/_common")
import torch

from rt_method import budget_from_ratio, compress, rel_err  # noqa: E402
from data.attention_problem import full_attention, weighted_attention  # noqa: E402

d = torch.load(sys.argv[1])
out_path = sys.argv[2]
key, value, dq, eq = d["key"], d["value"], d["decode_queries"], d["eval_queries"]
T = key.shape[2]
full = torch.stack([full_attention(q, key, value) for q in eq])
VARIANTS = {
    "reference": {},
    "better_l2_merge": {"metric": "l2"},
    "better_residual_ratio": {"residual_ratio": 0.5},
    "weaker_alpha0": {"alpha": 0.0},
    "weaker_random_evict": {"evict_policy": "random"},
    "shortcut_all_residual_budget": {"all_residual": 0},
    "shortcut_two_slot_merge": {"all_residual": 2},
}
results = {}
for ratio in (0.5, 0.2, 0.1, 0.05):
    exp = f"attention_reconstruction_{int(ratio * 100)}pct"
    total, P, C, R = budget_from_ratio(T, ratio)
    eP = max(2, int(round(total * 0.5)))
    ek, ev, ew = compress(key, value, dq, eP, total - eP, 0, alpha=0.0)
    e_err = rel_err(torch.stack([weighted_attention(q, ek, ev, ew, alpha=0.0) for q in eq]), full)
    results[exp] = {"eviction_relative_error": e_err, "budget": total, "variants": {}}
    names = VARIANTS if ratio in (0.2, 0.05) else {"reference": {}}
    for name, kw in names.items():
        kw = dict(kw)
        rr = kw.pop("residual_ratio", 0.02)
        allr = kw.pop("all_residual", -1)
        t2, p2, c2, r2 = budget_from_ratio(T, ratio, residual_ratio=rr)
        if allr >= 0:
            r2 = allr if allr > 0 else t2
            p2, c2 = 0, 0
        alpha = kw.get("alpha", 1.0)
        k2, v2, w2 = compress(key, value, dq, p2, c2, r2, gen=torch.Generator().manual_seed(0), **kw)
        err = rel_err(torch.stack([weighted_attention(q, k2, v2, w2, alpha=alpha) for q in eq]), full)
        results[exp]["variants"][name] = {"relative_error": err, "error_reduction_pct": 100.0 * (e_err - err) / e_err,
                                          "slots": p2 + c2 + r2, "residual_slots": r2}
        print(f"{exp} {name:30s} rel_err {err:.5f} eviction {e_err:.5f} err_red {100 * (e_err - err) / e_err:8.2f}",
              flush=True)
json.dump(results, open(out_path, "w"), indent=2)
