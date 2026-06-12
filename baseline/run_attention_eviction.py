from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "method"))

from zsmerge.core import run_attention_reconstruction


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--output", default="outputs/eviction_attention.json")
    parser.add_argument("--seq-len", type=int, default=512)
    parser.add_argument("--dim", type=int, default=64)
    parser.add_argument("--heads", type=int, default=8)
    parser.add_argument("--batches", type=int, default=8)
    parser.add_argument("--eval-queries", type=int, default=64)
    parser.add_argument("--seed", type=int, default=7)
    args = parser.parse_args()

    paired = run_attention_reconstruction(
        seq_len=args.seq_len,
        dim=args.dim,
        heads=args.heads,
        batches=args.batches,
        eval_queries=args.eval_queries,
        seed=args.seed,
    )
    results = {
        name: {
            "eviction_relative_error": metrics["eviction_relative_error"],
            "cache_retention_pct": metrics["cache_retention_pct"],
        }
        for name, metrics in paired.items()
    }
    out = Path(args.output)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps({"method": "eviction", "experiments": results}, indent=2) + "\n")
    print(json.dumps(results, indent=2))


if __name__ == "__main__":
    main()
