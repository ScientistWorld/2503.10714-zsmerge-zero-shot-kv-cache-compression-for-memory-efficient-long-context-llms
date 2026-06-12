from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

import torch

from data.attention_problem import (
    full_attention,
    make_clustered_attention_problem,
    weighted_attention,
    weighted_attention_weights,
)


def online_eviction_compress(
    key: torch.Tensor,
    value: torch.Tensor,
    decode_queries: torch.Tensor,
    total_budget: int,
    tail_ratio: float = 0.5,
    decay: float = 0.98,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Online proximity/context eviction baseline with no residual memory."""
    batch, heads, seq_len, dim = key.shape
    proximity_budget = max(2, int(round(total_budget * tail_ratio)))
    context_budget = total_budget - proximity_budget
    if context_budget < 1:
        raise ValueError("total budget too small for eviction baseline")

    compressed_key_chunks = []
    compressed_value_chunks = []
    compressed_weight_chunks = []
    for b in range(batch):
        per_head_key = []
        per_head_value = []
        per_head_weight = []
        for h in range(heads):
            prox_k, prox_v, prox_s = [], [], []
            ctx_k, ctx_v, ctx_s = [], [], []
            for t in range(seq_len):
                active_k = ctx_k + prox_k
                if active_k:
                    active_key = torch.stack(active_k).view(1, 1, -1, dim)
                    active_weight = torch.ones(1, 1, len(active_k), dtype=key.dtype, device=key.device)
                    query = decode_queries[t, b, h].view(1, 1, dim)
                    attn = weighted_attention_weights(query, active_key, active_weight, alpha=0.0).flatten()

                    scores = ctx_s + prox_s
                    for i, score_i in enumerate(scores):
                        scores[i] = decay * score_i + attn[i]
                    ctx_s = scores[: len(ctx_s)]
                    prox_s = scores[len(ctx_s) :]

                prox_k.append(key[b, h, t].clone())
                prox_v.append(value[b, h, t].clone())
                prox_s.append(torch.tensor(0.0, dtype=key.dtype, device=key.device))

                if len(prox_k) > proximity_budget:
                    ctx_k.append(prox_k.pop(0))
                    ctx_v.append(prox_v.pop(0))
                    ctx_s.append(prox_s.pop(0))

                if len(ctx_k) > context_budget:
                    evict = torch.argmin(torch.stack(ctx_s)).item()
                    ctx_k.pop(evict)
                    ctx_v.pop(evict)
                    ctx_s.pop(evict)

            head_k = prox_k + ctx_k
            head_v = prox_v + ctx_v
            per_head_key.append(torch.stack(head_k))
            per_head_value.append(torch.stack(head_v))
            per_head_weight.append(torch.ones(len(head_k), dtype=key.dtype, device=key.device))
        compressed_key_chunks.append(torch.stack(per_head_key))
        compressed_value_chunks.append(torch.stack(per_head_value))
        compressed_weight_chunks.append(torch.stack(per_head_weight))

    return torch.stack(compressed_key_chunks), torch.stack(compressed_value_chunks), torch.stack(compressed_weight_chunks)


def run_eviction_reconstruction(
    seq_len: int = 512,
    dim: int = 64,
    heads: int = 8,
    batches: int = 8,
    eval_queries: int = 64,
    clusters: int = 32,
    seed: int = 7,
    ratios: tuple[float, ...] = (0.5, 0.2, 0.1, 0.05),
) -> dict[str, dict[str, float]]:
    problem = make_clustered_attention_problem(
        seq_len=seq_len,
        dim=dim,
        heads=heads,
        batches=batches,
        eval_queries=eval_queries,
        clusters=clusters,
        seed=seed,
    )
    key = problem.key
    value = problem.value
    decode_queries = problem.decode_queries
    eval_queries_tensor = problem.eval_queries
    full = torch.stack([full_attention(q, key, value) for q in eval_queries_tensor])

    results: dict[str, dict[str, float]] = {}
    for ratio in ratios:
        total_budget = max(4, int(round(seq_len * ratio)))
        compressed_key, compressed_value, fusion_weight = online_eviction_compress(key, value, decode_queries, total_budget)
        out = torch.stack(
            [weighted_attention(q, compressed_key, compressed_value, fusion_weight, alpha=0.0) for q in eval_queries_tensor]
        )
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
    parser.add_argument("--clusters", type=int, default=32)
    parser.add_argument("--seed", type=int, default=7)
    args = parser.parse_args()

    results = run_eviction_reconstruction(
        seq_len=args.seq_len,
        dim=args.dim,
        heads=args.heads,
        batches=args.batches,
        eval_queries=args.eval_queries,
        clusters=args.clusters,
        seed=args.seed,
    )
    out = Path(args.output)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps({"method": "eviction", "experiments": results}, indent=2) + "\n")
    print(json.dumps(results, indent=2))


if __name__ == "__main__":
    main()
