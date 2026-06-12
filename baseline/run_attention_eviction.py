from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

import torch

from data.attention_problem import (
    contribution_scores,
    full_attention,
    make_clustered_attention_problem,
    weighted_attention,
)


def run_eviction_reconstruction(
    seq_len: int = 512,
    dim: int = 64,
    heads: int = 8,
    batches: int = 8,
    eval_queries: int = 64,
    seed: int = 7,
    ratios: tuple[float, ...] = (0.5, 0.2, 0.1, 0.05),
) -> dict[str, dict[str, float]]:
    problem = make_clustered_attention_problem(
        seq_len=seq_len,
        dim=dim,
        heads=heads,
        batches=batches,
        eval_queries=eval_queries,
        seed=seed,
    )
    key = problem.key
    value = problem.value
    score_queries = problem.score_queries
    score = contribution_scores(score_queries, key)
    full = torch.stack([full_attention(q, key, value) for q in score_queries])

    results: dict[str, dict[str, float]] = {}
    for ratio in ratios:
        total_budget = max(4, int(round(seq_len * ratio)))
        proximity = max(2, int(round(total_budget * 0.5)))
        context = total_budget - proximity
        prefix_len = seq_len - proximity
        top_idx = torch.topk(score[:, :, :prefix_len], k=min(context, prefix_len), dim=-1).indices
        top_idx = torch.sort(top_idx, dim=-1).values
        gather = top_idx[..., None].expand(-1, -1, -1, dim)
        context_key = torch.gather(key[:, :, :prefix_len], 2, gather)
        context_value = torch.gather(value[:, :, :prefix_len], 2, gather)
        prox_key = key[:, :, seq_len - proximity :]
        prox_value = value[:, :, seq_len - proximity :]
        compressed_key = torch.cat([context_key, prox_key], dim=2)
        compressed_value = torch.cat([context_value, prox_value], dim=2)
        fusion_weight = torch.ones(compressed_key.shape[:-1], dtype=key.dtype, device=key.device)
        out = torch.stack([weighted_attention(q, compressed_key, compressed_value, fusion_weight, alpha=0.0) for q in score_queries])
        denom = torch.linalg.vector_norm(full, dim=-1).clamp_min(1.0e-8)
        err = (torch.linalg.vector_norm(out - full, dim=-1) / denom).mean().item()
        results[f"attention_reconstruction_{int(ratio * 100)}pct"] = {
            "eviction_relative_error": err,
            "cache_retention_pct": 100.0 * total_budget / seq_len,
        }
    return results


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

    results = run_eviction_reconstruction(
        seq_len=args.seq_len,
        dim=args.dim,
        heads=args.heads,
        batches=args.batches,
        eval_queries=args.eval_queries,
        seed=args.seed,
    )
    out = Path(args.output)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps({"method": "eviction", "experiments": results}, indent=2) + "\n")
    print(json.dumps(results, indent=2))


if __name__ == "__main__":
    main()
