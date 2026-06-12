from __future__ import annotations

from dataclasses import dataclass
from math import sqrt

import torch
import torch.nn.functional as F


@dataclass(frozen=True)
class AttentionProblem:
    key: torch.Tensor
    value: torch.Tensor
    decode_queries: torch.Tensor
    eval_queries: torch.Tensor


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


def weighted_attention_weights(
    query: torch.Tensor,
    key: torch.Tensor,
    fusion_weight: torch.Tensor,
    alpha: float = 1.0,
) -> torch.Tensor:
    scale = 1.0 / sqrt(key.shape[-1])
    scores = torch.einsum("bhd,bhtd->bht", query, key) * scale
    scores = scores + alpha * torch.log(fusion_weight.clamp_min(1.0e-6))
    return F.softmax(scores, dim=-1)


def contribution_scores(queries: torch.Tensor, key: torch.Tensor, decay: float = 0.98) -> torch.Tensor:
    """Exponential-decay token contribution scores used by the benchmark."""
    score = torch.zeros(key.shape[:-1], dtype=key.dtype, device=key.device)
    scale = 1.0 / sqrt(key.shape[-1])
    for query in queries:
        attn = F.softmax(torch.einsum("bhd,bhtd->bht", query, key) * scale, dim=-1)
        score.mul_(decay).add_(attn)
    return score


def make_clustered_attention_problem(
    seq_len: int = 512,
    dim: int = 64,
    heads: int = 8,
    batches: int = 8,
    eval_queries: int = 64,
    clusters: int = 32,
    seed: int = 7,
) -> AttentionProblem:
    """Create a deterministic clustered KV problem for cache-compression tests.

    The query stream is sampled independently from the same latent clusters as
    the keys. This keeps the numerical reconstruction test focused on whether a
    compressed cache preserves attention mass across the whole prefix, rather
    than giving a pure recency baseline an artificial advantage by evaluating
    only queries tied to the final tokens.
    """
    torch.manual_seed(seed)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    centers = torch.randn(batches, heads, clusters, dim, device=device)
    assignments = torch.randint(0, clusters, (batches, heads, seq_len), device=device)
    key = torch.gather(centers, 2, assignments[..., None].expand(-1, -1, -1, dim))
    key = key + 0.08 * torch.randn_like(key)
    value_centers = torch.randn(batches, heads, clusters, dim, device=device)
    value = torch.gather(value_centers, 2, assignments[..., None].expand(-1, -1, -1, dim))
    value = value + 0.08 * torch.randn_like(value)

    decode_assignments = torch.randint(0, clusters, (batches, heads, seq_len), device=device)
    decode_queries = torch.gather(centers, 2, decode_assignments[..., None].expand(-1, -1, -1, dim))
    decode_queries = decode_queries + 0.25 * torch.randn_like(decode_queries)
    decode_queries = decode_queries.permute(2, 0, 1, 3).contiguous()

    eval_assignments = torch.randint(0, clusters, (batches, heads, eval_queries), device=device)
    eval_query_tensor = torch.gather(centers, 2, eval_assignments[..., None].expand(-1, -1, -1, dim))
    eval_query_tensor = eval_query_tensor + 0.25 * torch.randn_like(eval_query_tensor)
    eval_query_tensor = eval_query_tensor.permute(2, 0, 1, 3).contiguous()
    return AttentionProblem(key=key, value=value, decode_queries=decode_queries, eval_queries=eval_query_tensor)
