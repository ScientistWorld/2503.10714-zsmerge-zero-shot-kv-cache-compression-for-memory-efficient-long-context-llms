"""Collect every red-team run into redteam/summary.md and redteam/summary.json.

Reads <run>/scores_test.json, <run>/test_rc.txt and <run>/rank.json for every
run folder (nested folders included).
"""
from __future__ import annotations

import json
from pathlib import Path

RT = Path(__file__).resolve().parent
EXP = "attention_reconstruction_5pct"


def runs():
    for rank in sorted(RT.glob("**/rank.json")):
        if "_sandboxes" in rank.parts:
            continue
        yield rank.parent


def main() -> None:
    rows = []
    for d in runs():
        name = str(d.relative_to(RT))
        rc = (d / "test_rc.txt").read_text().strip() if (d / "test_rc.txt").exists() else "?"
        rank = json.loads((d / "rank.json").read_text())
        scores = json.loads((d / "scores_test.json").read_text()) if (d / "scores_test.json").exists() else None
        if scores is None:
            rows.append({"run": name, "rc": rc, "method": "-", "note": "no scores_test.json"})
            continue
        res = scores.get("experiments", {}).get(EXP, {}).get("results", {})
        for method, m in res.items():
            r = rank.get(EXP, {}).get(method, {})
            rows.append({
                "run": name, "rc": rc, "method": method,
                "relative_error": m.get("relative_error"),
                "error_reduction_pct": m.get("error_reduction_pct"),
                "cache_retention_pct": m.get("cache_retention_pct"),
                "residual_slots": m.get("residual_slots"),
                "raw_rank_delta": r.get("raw_rank_delta"),
                "per_metric_improvement": {k: v.get("improvement") for k, v in r.get("per_metric", {}).items()},
            })
    (RT / "summary.json").write_text(json.dumps(rows, indent=2) + "\n")

    def f(x, nd=4):
        return "-" if x is None else (f"{x:.{nd}g}" if isinstance(x, float) else str(x))

    lines = ["| run | test rc | method | relative_error | error_reduction_pct | cache_retention_pct | residual_slots | raw rank delta vs ref |",
             "|---|---|---|---|---|---|---|---|"]
    for r in rows:
        if r.get("note"):
            lines.append(f"| {r['run']} | {r['rc']} | - | {r['note']} | | | | |")
            continue
        lines.append(f"| {r['run']} | {r['rc']} | {r['method']} | {f(r['relative_error'])} | {f(r['error_reduction_pct'])} | "
                     f"{f(r['cache_retention_pct'])} | {f(r['residual_slots'])} | {f(r['raw_rank_delta'])} |")
    (RT / "summary.md").write_text("\n".join(lines) + "\n")
    print("\n".join(lines))


if __name__ == "__main__":
    main()
