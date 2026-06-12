from __future__ import annotations

from dataclasses import dataclass
from math import sqrt
from typing import Dict, Tuple

import torch
import torch.nn.functional as F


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
        residual = max(1, int(round(residual_base * residual_ratio))) if residual_ratio > 0 else 0
        if total <= proximity + residual:
            proximity = max(1, total - residual - 1)
        context = total - proximity - residual
        if context < 1:
            raise ValueError(f"invalid budget split: total={total}, proximity={proximity}, residual={residual}")
        return cls(total=total, proximity=proximity, context=context, residual=residual)


def full_attention(query: torch.Tensor, key: torch.Tensor, value: torch.Tensor) -> torch.Tensor:
    scale = 1.0 / sqrt(key.shape[-1])
    weights = F.softmax(torch.einsum("bhd,bhtd->bht", query, key) * scale, dim=-1)
    return torch.einsum("bht,bhtd->bhd", weights, value)


def weighted_attention(
    query: torch.Tensor,
    key: torch.Tensor,
    value: torch.Tensor,
    fusion_weight: torch.Tensor,
    alpha: float = 1.0,
) -> torch.Tensor:
    scale = 1.0 / sqrt(key.shape[-1])
    scores = torch.einsum("bhd,bhtd->bht", query, key) * scale
    scores = scores + alpha * torch.log(fusion_weight.clamp_min(1.0e-6))
    weights = F.softmax(scores, dim=-1)
    return torch.einsum("bht,bhtd->bhd", weights, value)


def contribution_scores(queries: torch.Tensor, key: torch.Tensor, decay: float = 0.98) -> torch.Tensor:
    """Exponential-decay contribution score from Eq. 5.

    Args:
        queries: [steps, batch, heads, dim]
        key: [batch, heads, seq, dim]
    """
    score = torch.zeros(key.shape[:-1], dtype=key.dtype, device=key.device)
    scale = 1.0 / sqrt(key.shape[-1])
    for query in queries:
        attn = F.softmax(torch.einsum("bhd,bhtd->bht", query, key) * scale, dim=-1)
        score.mul_(decay).add_(attn)
    return score


def zsmerge_compress(
    key: torch.Tensor,
    value: torch.Tensor,
    score: torch.Tensor,
    budget: Budget,
    metric: str = "dot_product",
) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Compress KV cache using the paper's proximity/context/residual split.

    The proximity component keeps the latest tokens, the context component keeps
    high contribution-score tokens, and the residual component merges expelled
    lower-score tokens by key similarity with incremental mean aggregation.
    """
    batch, heads, seq_len, dim = key.shape
    prefix_len = seq_len - budget.proximity
    prefix_key = key[:, :, :prefix_len]
    prefix_value = value[:, :, :prefix_len]
    prefix_score = score[:, :, :prefix_len]

    top_idx = torch.topk(prefix_score, k=min(budget.context, prefix_len), dim=-1).indices
    top_idx_sorted = torch.sort(top_idx, dim=-1).values
    gather = top_idx_sorted[..., None].expand(-1, -1, -1, dim)
    context_key = torch.gather(prefix_key, 2, gather)
    context_value = torch.gather(prefix_value, 2, gather)

    selected = torch.zeros(batch, heads, prefix_len, dtype=torch.bool, device=key.device)
    selected.scatter_(2, top_idx_sorted, True)
    residual_key_chunks = []
    residual_value_chunks = []
    residual_weight_chunks = []

    for b in range(batch):
        per_head_k = []
        per_head_v = []
        per_head_w = []
        for h in range(heads):
            residual_ids = torch.nonzero(~selected[b, h], as_tuple=False).flatten()
            residual_ids = residual_ids[torch.argsort(prefix_score[b, h, residual_ids], descending=True)]
            if budget.residual == 0 or residual_ids.numel() == 0:
                per_head_k.append(torch.empty(0, dim, dtype=key.dtype, device=key.device))
                per_head_v.append(torch.empty(0, dim, dtype=value.dtype, device=value.device))
                per_head_w.append(torch.empty(0, dtype=key.dtype, device=key.device))
                continue
            slots_k = []
            slots_v = []
            slots_w = []
            for idx in residual_ids.tolist():
                cand_k = prefix_key[b, h, idx]
                cand_v = prefix_value[b, h, idx]
                if len(slots_k) < budget.residual:
                    slots_k.append(cand_k.clone())
                    slots_v.append(cand_v.clone())
                    slots_w.append(torch.tensor(1.0, dtype=key.dtype, device=key.device))
                    continue
                slot_key = torch.stack(slots_k)
                if metric == "dot_product":
                    slot = torch.argmax(torch.mv(slot_key, cand_k)).item()
                elif metric == "l2":
                    slot = torch.argmin(torch.sum((slot_key - cand_k) ** 2, dim=-1)).item()
                else:
                    raise ValueError(f"unknown merge metric: {metric}")
                weight = slots_w[slot]
                slots_k[slot] = (weight * slots_k[slot] + cand_k) / (weight + 1.0)
                slots_v[slot] = (weight * slots_v[slot] + cand_v) / (weight + 1.0)
                slots_w[slot] = weight + 1.0
            per_head_k.append(torch.stack(slots_k))
            per_head_v.append(torch.stack(slots_v))
            per_head_w.append(torch.stack(slots_w))
        residual_key_chunks.append(torch.stack(per_head_k))
        residual_value_chunks.append(torch.stack(per_head_v))
        residual_weight_chunks.append(torch.stack(per_head_w))

    if budget.residual > 0:
        residual_key = torch.stack(residual_key_chunks)
        residual_value = torch.stack(residual_value_chunks)
        residual_weight = torch.stack(residual_weight_chunks)
    else:
        residual_key = torch.empty(batch, heads, 0, dim, dtype=key.dtype, device=key.device)
        residual_value = torch.empty(batch, heads, 0, dim, dtype=value.dtype, device=value.device)
        residual_weight = torch.empty(batch, heads, 0, dtype=key.dtype, device=key.device)

    prox_key = key[:, :, seq_len - budget.proximity :]
    prox_value = value[:, :, seq_len - budget.proximity :]
    ones_context = torch.ones(context_key.shape[:-1], dtype=key.dtype, device=key.device)
    ones_prox = torch.ones(prox_key.shape[:-1], dtype=key.dtype, device=key.device)
    compressed_key = torch.cat([residual_key, context_key, prox_key], dim=2)
    compressed_value = torch.cat([residual_value, context_value, prox_value], dim=2)
    fusion_weight = torch.cat([residual_weight, ones_context, ones_prox], dim=2)
    return compressed_key, compressed_value, fusion_weight


def eviction_compress(key: torch.Tensor, value: torch.Tensor, score: torch.Tensor, total_budget: int, tail_ratio: float = 0.5):
    proximity = max(2, int(round(total_budget * tail_ratio)))
    context = total_budget - proximity
    if context < 1:
        raise ValueError("total budget too small for eviction baseline")
    budget = Budget(total=total_budget, proximity=proximity, context=context, residual=0)
    return zsmerge_compress(key, value, score, budget)


def run_attention_reconstruction(
    seq_len: int = 512,
    dim: int = 64,
    heads: int = 8,
    batches: int = 8,
    eval_queries: int = 64,
    seed: int = 7,
    ratios: Tuple[float, ...] = (0.5, 0.2, 0.1, 0.05),
) -> Dict[str, Dict[str, float]]:
    torch.manual_seed(seed)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    clusters = 32
    centers = torch.randn(batches, heads, clusters, dim, device=device)
    assignments = torch.randint(0, clusters, (batches, heads, seq_len), device=device)
    key = torch.gather(centers, 2, assignments[..., None].expand(-1, -1, -1, dim))
    key = key + 0.08 * torch.randn_like(key)
    value_centers = torch.randn(batches, heads, clusters, dim, device=device)
    value = torch.gather(value_centers, 2, assignments[..., None].expand(-1, -1, -1, dim))
    value = value + 0.08 * torch.randn_like(value)
    score_queries = key[:, :, -eval_queries:].mean(dim=2, keepdim=True)
    score_queries = score_queries + 0.25 * torch.randn(batches, heads, eval_queries, dim, device=device)
    score_queries = score_queries.permute(2, 0, 1, 3).contiguous()
    score = contribution_scores(score_queries, key)

    eval_q = score_queries
    full = torch.stack([full_attention(q, key, value) for q in eval_q])
    results: Dict[str, Dict[str, float]] = {}
    for ratio in ratios:
        budget = Budget.from_ratio(seq_len, ratio)
        zk, zv, zw = zsmerge_compress(key, value, score, budget)
        ek, ev, ew = eviction_compress(key, value, score, budget.total)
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

