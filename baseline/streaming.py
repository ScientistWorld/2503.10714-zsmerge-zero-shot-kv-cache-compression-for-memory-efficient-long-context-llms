"""StreamingLLM baseline (attention sinks + sliding window), a baseline of the paper.

Keeps the first `sinks` tokens and the most recent B - sinks tokens; every
other token is discarded. No attention statistics are used.
Benchmark interface: see briefing/evaluation.md.
"""
from __future__ import annotations

import torch


class StreamingCompressor:
    def __init__(self, sinks: int = 4) -> None:
        self.sinks = int(sinks)

    def prefill(self, key, value, query, budget):
        n, t, d = key.shape
        sinks = min(self.sinks, budget)
        if t <= budget:
            idx = torch.arange(t)
        else:
            idx = torch.cat([torch.arange(sinks), torch.arange(t - (budget - sinks), t)])
        aux = idx.to(torch.float32)[None, :, None].expand(n, -1, 1).clone()
        return {"key": key[:, idx].clone(), "value": value[:, idx].clone(),
                "bias": torch.zeros(n, idx.numel()), "aux": aux}

    def decode(self, state, key, value, query, budget):
        k = torch.cat([state["key"], key[:, None]], 1)
        v = torch.cat([state["value"], value[:, None]], 1)
        pos = state["aux"][..., 0]
        pos = torch.cat([pos, pos.max(dim=1, keepdim=True).values + 1.0], 1)
        n, s, d = k.shape
        if s > budget:
            drop = pos.masked_fill(pos < self.sinks, float("inf")).argmin(dim=1)
            keep = torch.ones(n, s, dtype=torch.bool)
            keep[torch.arange(n), drop] = False
            k, v, pos = k[keep].view(n, s - 1, d), v[keep].view(n, s - 1, d), pos[keep].view(n, s - 1)
        return {"key": k, "value": v, "bias": torch.zeros(n, k.shape[1]), "aux": pos[..., None].clone()}


def make_compressor(**kwargs) -> StreamingCompressor:
    return StreamingCompressor(**kwargs)
