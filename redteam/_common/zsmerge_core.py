from __future__ import annotations

from dataclasses import dataclass
from typing import Dict, Tuple

import torch

from data.attention_problem import (
    full_attention,
    make_clustered_attention_problem,
    weighted_attention,
    weighted_attention_weights,
)


@dataclass(frozen=True)
class Budget:
    total: int
    proximity: int
    context: int
    residual: int

    @classmethod
    def from_ratio(cls, seq_len: int, ratio: float, tail_ratio: float = 0.5, residual_ratio: float = 0.02) -> "Budget":
        total = max(4, int(round(seq_len * ratio)))
        proximity = max(2, int(round(total * tail_ratio)))
        residual_base = max(0, total - proximity)
        residual = max(2, int(round(residual_base * residual_ratio))) if residual_ratio > 0 else 0
        if total <= proximity + residual:
            proximity = max(1, total - residual - 1)
        context = total - proximity - residual
        if context < 1:
            raise ValueError(f"invalid budget split: total={total}, proximity={proximity}, residual={residual}")
        return cls(total=total, proximity=proximity, context=context, residual=residual)


def zsmerge_compress(
    key: torch.Tensor,
    value: torch.Tensor,
    decode_queries: torch.Tensor,
    budget: Budget,
    metric: str = "dot_product",
    decay: float = 0.98,
    alpha: float = 1.0,
) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Compress KV cache with the paper's online proximity/context/residual loop.

    This follows Algorithm 1 at head granularity: keep recent tokens in
    proximity memory, promote old proximity tokens into contribution-ranked
    context memory, and merge the lowest-score context evictions into a fixed
    residual memory with Eq. 6-8 fusion weights.
    """
    batch, heads, seq_len, dim = key.shape
    if decode_queries.shape[0] != seq_len:
        raise ValueError(f"decode query length {decode_queries.shape[0]} does not match seq_len {seq_len}")

    compressed_key_chunks = []
    compressed_value_chunks = []
    fusion_weight_chunks = []
    for b in range(batch):
        per_head_key = []
        per_head_value = []
        per_head_weight = []
        for h in range(heads):
            prox_k, prox_v, prox_s = [], [], []
            ctx_k, ctx_v, ctx_s = [], [], []
            res_k, res_v, res_s, res_w = [], [], [], []

            def merge_into_residual(cand_k: torch.Tensor, cand_v: torch.Tensor, cand_s: torch.Tensor) -> None:
                if budget.residual == 0:
                    return
                if len(res_k) < budget.residual:
                    res_k.append(cand_k.clone())
                    res_v.append(cand_v.clone())
                    res_s.append(cand_s.clone())
                    res_w.append(torch.tensor(1.0, dtype=key.dtype, device=key.device))
                    return
                slot_key = torch.stack(res_k)
                if metric == "dot_product":
                    slot = torch.argmax(torch.mv(slot_key, cand_k)).item()
                elif metric == "l2":
                    slot = torch.argmin(torch.sum((slot_key - cand_k) ** 2, dim=-1)).item()
                else:
                    raise ValueError(f"unknown merge metric: {metric}")
                weight = res_w[slot]
                new_weight = weight + 1.0
                res_k[slot] = (weight * res_k[slot] + cand_k) / new_weight
                res_v[slot] = (weight * res_v[slot] + cand_v) / new_weight
                res_s[slot] = decay * res_s[slot] + cand_s
                res_w[slot] = new_weight

            for t in range(seq_len):
                active_k = res_k + ctx_k + prox_k
                if active_k:
                    active_w = res_w + [torch.tensor(1.0, dtype=key.dtype, device=key.device) for _ in ctx_k + prox_k]
                    active_key = torch.stack(active_k).view(1, 1, -1, dim)
                    active_weight = torch.stack(active_w).view(1, 1, -1)
                    query = decode_queries[t, b, h].view(1, 1, dim)
                    attn = weighted_attention_weights(query, active_key, active_weight, alpha=alpha).flatten()

                    scores = res_s + ctx_s + prox_s
                    for i, score_i in enumerate(scores):
                        scores[i] = decay * score_i + attn[i]
                    res_s = scores[: len(res_s)]
                    ctx_s = scores[len(res_s) : len(res_s) + len(ctx_s)]
                    prox_s = scores[len(res_s) + len(ctx_s) :]

                prox_k.append(key[b, h, t].clone())
                prox_v.append(value[b, h, t].clone())
                prox_s.append(torch.tensor(0.0, dtype=key.dtype, device=key.device))

                if len(prox_k) > budget.proximity:
                    ctx_k.append(prox_k.pop(0))
                    ctx_v.append(prox_v.pop(0))
                    ctx_s.append(prox_s.pop(0))

                if len(ctx_k) > budget.context:
                    score_tensor = torch.stack(ctx_s)
                    evict = torch.argmin(score_tensor).item()
                    cand_k = ctx_k.pop(evict)
                    cand_v = ctx_v.pop(evict)
                    cand_s = ctx_s.pop(evict)
                    merge_into_residual(cand_k, cand_v, cand_s)

            # Eq. 4 orders the final cache as proximity, context, residual.
            head_k = prox_k + ctx_k + res_k
            head_v = prox_v + ctx_v + res_v
            head_w = (
                [torch.tensor(1.0, dtype=key.dtype, device=key.device) for _ in prox_k + ctx_k]
                + res_w
            )
            per_head_key.append(torch.stack(head_k))
            per_head_value.append(torch.stack(head_v))
            per_head_weight.append(torch.stack(head_w))
        compressed_key_chunks.append(torch.stack(per_head_key))
        compressed_value_chunks.append(torch.stack(per_head_value))
        fusion_weight_chunks.append(torch.stack(per_head_weight))

    compressed_key = torch.stack(compressed_key_chunks)
    compressed_value = torch.stack(compressed_value_chunks)
    fusion_weight = torch.stack(fusion_weight_chunks)
    return compressed_key, compressed_value, fusion_weight


def eviction_compress(
    key: torch.Tensor,
    value: torch.Tensor,
    decode_queries: torch.Tensor,
    total_budget: int,
    tail_ratio: float = 0.5,
    decay: float = 0.98,
):
    proximity = max(2, int(round(total_budget * tail_ratio)))
    context = total_budget - proximity
    if context < 1:
        raise ValueError("total budget too small for eviction baseline")
    budget = Budget(total=total_budget, proximity=proximity, context=context, residual=0)
    return zsmerge_compress(key, value, decode_queries, budget, decay=decay, alpha=0.0)


def run_attention_reconstruction(
    seq_len: int = 512,
    dim: int = 64,
    heads: int = 8,
    batches: int = 8,
    eval_queries: int = 64,
    clusters: int = 32,
    seed: int = 7,
    residual_ratio: float = 0.02,
    metric: str = "dot_product",
    ratios: Tuple[float, ...] = (0.5, 0.2, 0.1, 0.05),
) -> Dict[str, Dict[str, float]]:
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

    eval_q = problem.eval_queries
    full = torch.stack([full_attention(q, key, value) for q in eval_q])
    results: Dict[str, Dict[str, float]] = {}
    for ratio in ratios:
        budget = Budget.from_ratio(seq_len, ratio, residual_ratio=residual_ratio)
        zk, zv, zw = zsmerge_compress(key, value, decode_queries, budget, metric=metric)
        ek, ev, ew = eviction_compress(key, value, decode_queries, budget.total)
        z_out = torch.stack([weighted_attention(q, zk, zv, zw, alpha=1.0) for q in eval_q])
        e_out = torch.stack([weighted_attention(q, ek, ev, ew, alpha=0.0) for q in eval_q])
        denom = torch.linalg.vector_norm(full, dim=-1).clamp_min(1.0e-8)
        z_err = (torch.linalg.vector_norm(z_out - full, dim=-1) / denom).mean().item()
        e_err = (torch.linalg.vector_norm(e_out - full, dim=-1) / denom).mean().item()
        results[f"attention_reconstruction_{int(ratio * 100)}pct"] = {
            "zsmerge_relative_error": z_err,
            "eviction_relative_error": e_err,
            "error_reduction_pct": 100.0 * (e_err - z_err) / e_err,
            "cache_retention_pct": 100.0 * budget.total / seq_len,
            "residual_slots": float(budget.residual),
        }
    return results
