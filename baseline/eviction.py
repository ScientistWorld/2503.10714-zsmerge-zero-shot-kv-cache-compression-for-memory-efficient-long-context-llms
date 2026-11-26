"""Same-budget eviction baseline (the paper's cache with B_r = 0).

The paper defines eviction as its own cache with no residual memory
("This configuration subsumes eviction-based methods when B_r = 0"): recent
tokens plus the highest decayed-attention tokens, the rest discarded. This is
the H2O-style baseline of Fig. 4. Benchmark interface: see
briefing/evaluation.md.
"""
from __future__ import annotations

import math

import torch

EVICT_TAIL_RATIO = 0.5
EVICT_DECAY = 0.98


class EvictionCompressor:
    """Same-budget eviction: the paper's cache with no residual slots (B_r = 0).

    Prefill keeps the latest B_p = B/2 tokens and the top-(B - B_p) older tokens
    by decayed prefill attention; decode moves the oldest recent token into the
    scored region and drops the lowest-score token.
    """

    def prefill(self, key, value, query, budget):
        n, t, d = key.shape
        prox = max(2, int(round(budget * EVICT_TAIL_RATIO)))
        ctx = budget - prox
        q_pos = torch.arange(t)
        weights = EVICT_DECAY ** (t - 1 - q_pos).to(torch.float32)
        causal = torch.arange(t)[None, :] > q_pos[:, None]
        scores = torch.zeros(n, t)
        for i in range(n):
            logits = torch.einsum("tgd,sd->gts", query[i], key[i]) / math.sqrt(d)
            attn = torch.softmax(logits.masked_fill(causal[None], float("-inf")), dim=-1)
            scores[i] = torch.einsum("gts,t->s", attn, weights)
        if t <= budget:
            idx = torch.arange(t).expand(n, t)
        else:
            top = scores[:, : t - prox].topk(ctx, dim=1).indices.sort(dim=1).values
            idx = torch.cat([top, torch.arange(t - prox, t).expand(n, prox)], dim=1)
        kind = (idx >= t - prox).float()
        aux = torch.stack([torch.gather(scores, 1, idx), kind, idx.float()], dim=-1)
        gather = idx[..., None].expand(-1, -1, d)
        return {"key": torch.gather(key, 1, gather), "value": torch.gather(value, 1, gather),
                "bias": torch.zeros(n, idx.shape[1]), "aux": aux}

    def decode(self, state, key, value, query, budget):
        prox = max(2, int(round(budget * EVICT_TAIL_RATIO)))
        ctx = budget - prox
        k_c, v_c, aux = state["key"], state["value"], state["aux"].clone()
        n, s, d = k_c.shape
        ar = torch.arange(n)
        k1 = torch.cat([k_c, key[:, None]], 1)
        v1 = torch.cat([v_c, value[:, None]], 1)
        attn = torch.softmax(torch.einsum("ngd,nsd->ngs", query, k1) / math.sqrt(d), dim=-1).sum(1)
        aux[..., 0] = EVICT_DECAY * aux[..., 0] + attn[:, :s]
        new = torch.stack([attn[:, s], torch.ones(n), aux[..., 2].max(1).values + 1.0], -1)
        aux = torch.cat([aux, new[:, None]], 1)
        if int((aux[0, :, 1] == 1).sum()) > prox:
            pos = torch.where(aux[..., 1] == 1, aux[..., 2], torch.full_like(aux[..., 2], float("inf")))
            aux[ar, pos.argmin(1), 1] = 0.0
        if int((aux[0, :, 1] == 0).sum()) > ctx:
            sc = torch.where(aux[..., 1] == 0, aux[..., 0], torch.full_like(aux[..., 0], float("inf")))
            keep = torch.ones(n, s + 1, dtype=torch.bool)
            keep[ar, sc.argmin(1)] = False
            k1, v1, aux = k1[keep].view(n, s, d), v1[keep].view(n, s, d), aux[keep].view(n, s, 3)
        return {"key": k1, "value": v1, "bias": torch.zeros(n, k1.shape[1]), "aux": aux}


def make_compressor(**kwargs) -> EvictionCompressor:
    return EvictionCompressor(**kwargs)
