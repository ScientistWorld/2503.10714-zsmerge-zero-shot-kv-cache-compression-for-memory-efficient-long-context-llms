from __future__ import annotations

import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from zsmerge.core import run_attention_reconstruction


def main() -> None:
    results = []
    for clusters in (2, 4, 8, 16, 32):
        for residual_ratio in (0.02, 0.05, 0.1):
            for metric in ("dot_product", "l2"):
                metrics = run_attention_reconstruction(
                    seq_len=256,
                    dim=64,
                    heads=4,
                    batches=2,
                    eval_queries=32,
                    clusters=clusters,
                    residual_ratio=residual_ratio,
                    metric=metric,
                    ratios=(0.2,),
                )["attention_reconstruction_20pct"]
                results.append(
                    {
                        "clusters": clusters,
                        "residual_ratio": residual_ratio,
                        "metric": metric,
                        **metrics,
                    }
                )

    results.sort(key=lambda row: row["error_reduction_pct"], reverse=True)
    out = Path("tmp/attention_sweep.json")
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(results, indent=2) + "\n")
    print(json.dumps(results[:12], indent=2))


if __name__ == "__main__":
    main()
