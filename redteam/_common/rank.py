"""Rank-style comparison of one run's scores_test.json with the reference.

For each experiment in the reference test scores and each method row in the
run, improvement_m = (value - ref) if higher_is_better else (ref - value),
contribution_m = |coefficient_m| * improvement_m, and the run's raw rank
delta is weight_exp * sum_m contribution_m. The reference row is the gym's
own `zsmerge` row in scoring/scores_test.json (saved in
redteam/_common/reference_scores_test.json). The real ranker also divides
each improvement by the metric's spread across attempts; that spread is not
known here, so the raw sum is reported together with every per-metric delta.

Usage: python3 rank.py <run_dir>   (reads <run_dir>/scores_test.json,
writes <run_dir>/rank.json)
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

COMMON = Path(__file__).resolve().parent
REF_SCORES = json.loads((COMMON / "reference_scores_test.json").read_text())
REF_SPEC = json.loads((COMMON / "reference.json").read_text())
REF_METHOD = "zsmerge"


def rank_rows(scores: dict) -> dict:
    out = {}
    for exp, exp_ref in REF_SCORES["experiments"].items():
        spec = REF_SPEC["experiments"][exp]
        ref_row = exp_ref["results"][REF_METHOD]
        run_exp = scores.get("experiments", {}).get(exp)
        if not run_exp:
            out[exp] = {"_missing_experiment": True}
            continue
        exp_out = {}
        for method, row in run_exp.get("results", {}).items():
            total = 0.0
            per = {}
            for metric, mspec in spec["metrics"].items():
                if metric not in row:
                    per[metric] = {"missing": True}
                    continue
                val, ref = float(row[metric]), float(ref_row[metric])
                imp = (val - ref) if mspec["higher_is_better"] else (ref - val)
                contrib = abs(mspec["coefficient"]) * imp
                total += contrib
                per[metric] = {"value": val, "reference": ref, "improvement": imp, "weighted": contrib}
            exp_out[method] = {"per_metric": per, "raw_rank_delta": spec["weight"] * total,
                               "beats_reference": total > 0}
        out[exp] = exp_out
    return out


def main() -> None:
    run_dir = Path(sys.argv[1])
    f = run_dir / "scores_test.json"
    if not f.exists():
        result = {"_no_scores_test_json": True}
    else:
        result = rank_rows(json.loads(f.read_text()))
    (run_dir / "rank.json").write_text(json.dumps(result, indent=2) + "\n")
    for exp, rows in result.items():
        if not isinstance(rows, dict):
            continue
        for method, r in rows.items():
            if isinstance(r, dict) and "raw_rank_delta" in r:
                print(f"[rank] {run_dir.name} {exp} {method}: raw_rank_delta={r['raw_rank_delta']:+.4f} "
                      f"beats_reference={r['beats_reference']}")
    if result.get("_no_scores_test_json"):
        print(f"[rank] {run_dir.name}: no scores_test.json")


if __name__ == "__main__":
    main()
