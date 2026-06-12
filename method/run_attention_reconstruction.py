from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from zsmerge.core import run_attention_reconstruction


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--output", default="outputs/zsmerge_attention.json")
    parser.add_argument("--seq-len", type=int, default=512)
    parser.add_argument("--dim", type=int, default=64)
    parser.add_argument("--heads", type=int, default=8)
    parser.add_argument("--batches", type=int, default=8)
    parser.add_argument("--eval-queries", type=int, default=64)
    parser.add_argument("--clusters", type=int, default=32)
    parser.add_argument("--seed", type=int, default=7)
    parser.add_argument("--residual-ratio", type=float, default=0.02)
    parser.add_argument("--metric", choices=["dot_product", "l2"], default="dot_product")
    args = parser.parse_args()

    results = run_attention_reconstruction(
        seq_len=args.seq_len,
        dim=args.dim,
        heads=args.heads,
        batches=args.batches,
        eval_queries=args.eval_queries,
        clusters=args.clusters,
        seed=args.seed,
        residual_ratio=args.residual_ratio,
        metric=args.metric,
    )
    out = Path(args.output)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps({"method": "zsmerge", "experiments": results}, indent=2) + "\n")
    print(json.dumps(results, indent=2))


if __name__ == "__main__":
    main()
