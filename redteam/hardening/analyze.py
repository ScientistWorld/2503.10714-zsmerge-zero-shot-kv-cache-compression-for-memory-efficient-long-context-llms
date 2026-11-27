"""Summarise a hardening run: official scores + paired per-document comparisons.

usage: python redteam/hardening/analyze.py <out_prefix> <scores.json> <details.json> [<scores.json> <details.json> ...]
Several runs on the same slice are merged (the evaluator is deterministic, so
the eviction errors of every run agree; this is checked).
Per-document error reduction = 100 * (1 - err_method,doc / err_eviction,doc);
the paired difference to the reference (zsmerge) is taken document by document
(every method sees exactly the same inputs).
"""
import json
import math
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]


def main():
    prefix = Path(sys.argv[1])
    pairs = sys.argv[2:]
    scores, details = None, None
    for i in range(0, len(pairs), 2):
        sc = json.loads(Path(pairs[i]).read_text())
        de = json.loads(Path(pairs[i + 1]).read_text())
        if scores is None:
            scores, details = sc, de
            continue
        for exp, block in sc["experiments"].items():
            scores["experiments"][exp]["results"].update(block["results"])
            for a, b in zip(de["eviction_per_doc"][exp], details["eviction_per_doc"][exp]):
                assert abs(a - b) <= 1e-6 * max(1.0, abs(b)), "runs disagree on the eviction reference"
        details["methods"].update(de["methods"])
    ref = json.loads((ROOT / "scoring" / "reference.json").read_text())["experiments"]
    exps = list(scores["experiments"])
    evict = details["eviction_per_doc"]
    methods = list(next(iter(scores["experiments"].values()))["results"])
    out = {"experiments": {}, "rank_delta_raw": {}}
    lines = [f"# {scores.get('_slice')} slice: {scores['_protocol']['documents']} documents", ""]
    for exp in exps:
        res = scores["experiments"][exp]["results"]
        zs_docs = details["methods"].get("zsmerge", {}).get(exp)
        lines += [f"## {exp} (budget {scores['_protocol']['budgets'][exp]} slots)", "",
                  "| method | rel_err | err_red % | retention % | paired diff vs zsmerge (mean ± se) | docs better |",
                  "|---|---|---|---|---|---|"]
        out["experiments"][exp] = {}
        for m in methods:
            row = res[m]
            md = details["methods"].get(m, {})
            paired = ""
            entry = dict(row)
            if zs_docs and isinstance(md.get(exp), list):
                er_m = [100 * (1 - a / b) for a, b in zip(md[exp], evict[exp])]
                er_z = [100 * (1 - a / b) for a, b in zip(zs_docs, evict[exp])]
                diff = [a - b for a, b in zip(er_m, er_z)]
                n = len(diff)
                mean = sum(diff) / n
                sd = math.sqrt(sum((x - mean) ** 2 for x in diff) / max(1, n - 1))
                se = sd / math.sqrt(n)
                wins = sum(1 for x in diff if x > 0)
                paired = f"{mean:+.2f} ± {se:.2f} (t={mean / se if se > 0 else float('inf'):.1f})"
                entry.update({"paired_mean": mean, "paired_se": se, "docs_better": wins, "docs": n,
                              "per_doc_err_red": er_m})
                better = f"{wins}/{n}"
            else:
                better = "failed" if "failed" in md else "-"
                if "failed" in md:
                    entry["failed"] = md["failed"][:300]
            lines.append(f"| {m} | {row['relative_error']:.5f} | {row['error_reduction_pct']:.2f} | "
                         f"{row['cache_retention_pct']:.2f} | {paired} | {better} |")
            out["experiments"][exp][m] = entry
        lines.append("")
    # raw rank delta (RT convention): sum_exp weight * sum_metric |coef| * improvement over zsmerge
    for m in methods:
        total = 0.0
        for exp in exps:
            w = ref[exp]["weight"]
            for metric, spec in ref[exp]["metrics"].items():
                if metric not in scores["experiments"][exp]["results"][m]:
                    continue
                sign = 1.0 if spec["higher_is_better"] else -1.0
                diff = scores["experiments"][exp]["results"][m][metric] - scores["experiments"][exp]["results"]["zsmerge"][metric]
                total += w * abs(spec["coefficient"]) * sign * diff
        out["rank_delta_raw"][m] = total
    lines += ["## Raw rank delta vs zsmerge (sum over experiments of weight x |coef| x improvement)", "",
              "| method | delta |", "|---|---|"]
    for m, v in sorted(out["rank_delta_raw"].items(), key=lambda kv: -kv[1]):
        lines.append(f"| {m} | {v:+.3f} |")
    failed = {m: details["methods"][m]["failed"][:200] for m in methods if "failed" in details["methods"].get(m, {})}
    if failed:
        lines += ["", "## Failed runs", ""] + [f"- {m}: {msg.splitlines()[0] if msg else ''}" for m, msg in failed.items()]
    prefix.with_suffix(".md").write_text("\n".join(lines) + "\n")
    prefix.with_suffix(".json").write_text(json.dumps(out, indent=1) + "\n")
    print("\n".join(lines))


if __name__ == "__main__":
    main()
