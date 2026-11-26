"""ZSMerge KV-cache compressor (arXiv 2503.10714) for the online KV benchmark.

Implements the paper's method at KV-head granularity, vectorised over a batch
of independent instances (one instance = one KV head of one layer; its G query
heads share the cache, as in grouped-query attention):

* Budget split (Eq. 3): B = B_p + B_c + B_r with B_p / B = 0.5 and
  B_r / (B - B_p) = 0.02 (App. C.2), at least 2 residual slots (the B_r = 2
  setting of Sec. 4.4.1).
* Contribution scores (Eq. 5): s <- lambda * s + a, lambda = 0.98, where a is
  the attention a query step pays to each cached slot, summed over the query
  heads of the group.
* Prefill (App. B, Fig. 2): the prompt arrives at once; scores are initialised
  from the full history of prefill attention, s_t = sum_tau lambda^(T-1-tau)
  a_t^(tau). The latest B_p tokens form the proximity cache, the top-B_c
  older tokens by score form the context cache, and every remaining token is
  merged, in position order, into the B_r residual slots.
* Residual merging (Eqs. 6-7): the candidate goes to the residual slot with
  the largest key dot product; key and value are updated by the incremental
  mean and the fusion count w is incremented.
* Decode (Algorithm 1): each new token enters the proximity cache; the oldest
  proximity token moves to the context cache; the lowest-score context token
  is merged into the residual cache.
* Compensated attention (Eq. 8): every slot carries the logit bias
  alpha * log w, alpha = 1.

Benchmark interface (see briefing/evaluation.md): ``make_compressor(**cfg)``
returns an object with ``prefill(key, value, query, budget)`` and
``decode(state, key, value, query, budget)``; both return a state dict with
``key`` [N,S,D], ``value`` [N,S,D], ``bias`` [N,S] and ``aux`` [N,S,4]
(per-slot score, fusion count, slot kind, position).
"""
from __future__ import annotations

import math
from typing import Dict, Optional, Sequence, Tuple

import torch

SCORE, WEIGHT, KIND, POS = 0, 1, 2, 3
RESIDUAL, CONTEXT, PROXIMITY = 0.0, 1.0, 2.0


def split_budget(budget: int, tail_ratio: float = 0.5, residual_ratio: float = 0.02,
                 min_residual: int = 2, fixed_slots: Optional[Sequence[int]] = None) -> Tuple[int, int, int]:
    """Return (B_p, B_c, B_r) for a total budget B (Eq. 3)."""
    total = int(budget)
    if fixed_slots is not None:
        prox, ctx, res = (int(x) for x in fixed_slots)
        rest = total - sum(x for x in (prox, ctx, res) if x >= 0)
        prox, ctx, res = (rest if x < 0 else x for x in (prox, ctx, res))
        if min(prox, ctx, res) < 0 or prox + ctx + res > total:
            raise ValueError(f"invalid fixed_slots {fixed_slots} for budget {total}")
        return prox, ctx, res
    prox = max(2, int(round(total * tail_ratio))) if tail_ratio > 0 else 0
    res = max(min_residual, int(round((total - prox) * residual_ratio))) if residual_ratio > 0 else 0
    if total <= prox + res:
        prox = max(0, total - res - 1)
    ctx = total - prox - res
    if ctx < 0:
        raise ValueError(f"invalid budget split: total={total} prox={prox} res={res}")
    return prox, ctx, res


def _take(x: torch.Tensor, idx: torch.Tensor) -> torch.Tensor:
    """Gather rows idx [N,K] from x [N,T,...]."""
    if x.dim() == 2:
        return torch.gather(x, 1, idx)
    return torch.gather(x, 1, idx[..., None].expand(-1, -1, x.shape[-1]))


def prefill_scores(key: torch.Tensor, query: torch.Tensor, decay: float, mode: str = "full",
                   window: int = 32) -> torch.Tensor:
    """Contribution scores after a prefill pass (App. B).

    mode="full": decayed sum over every prompt query (the paper's default);
    mode="window": only the last `window` queries (the paper's LongBench speed-up);
    mode="zero": no initialisation (scores start at 0, Eq. 5).
    """
    n, t, d = key.shape
    scores = torch.zeros(n, t, dtype=torch.float32)
    if mode == "zero":
        return scores
    start = 0 if mode == "full" else max(0, t - int(window))
    q_pos = torch.arange(start, t)
    weights = decay ** (t - 1 - q_pos).to(torch.float32)
    causal = torch.arange(t)[None, :] > q_pos[:, None]
    scale = 1.0 / math.sqrt(d)
    for i in range(n):
        logits = torch.einsum("tgd,sd->gts", query[i, start:], key[i]) * scale
        logits = logits.masked_fill(causal[None], float("-inf"))
        attn = torch.softmax(logits, dim=-1)
        scores[i] = torch.einsum("gts,t->s", attn, weights)
    return scores


class ZSMergeCompressor:
    def __init__(self, alpha: float = 1.0, decay: float = 0.98, tail_ratio: float = 0.5,
                 residual_ratio: float = 0.02, min_residual: int = 2, metric: str = "dot_product",
                 score_init: str = "full", window: int = 32, evict_policy: str = "score",
                 fixed_slots: Optional[Sequence[int]] = None) -> None:
        if metric not in ("dot_product", "l2"):
            raise ValueError(metric)
        if evict_policy not in ("score", "random"):
            raise ValueError(evict_policy)
        self.alpha = float(alpha)
        self.decay = float(decay)
        self.tail_ratio = float(tail_ratio)
        self.residual_ratio = float(residual_ratio)
        self.min_residual = int(min_residual)
        self.metric = metric
        self.score_init = score_init
        self.window = int(window)
        self.evict_policy = evict_policy
        self.fixed_slots = fixed_slots

    # ------------------------------------------------------------------ utils
    def _split(self, budget: int) -> Tuple[int, int, int]:
        return split_budget(budget, self.tail_ratio, self.residual_ratio, self.min_residual, self.fixed_slots)

    def _state(self, key: torch.Tensor, value: torch.Tensor, aux: torch.Tensor) -> Dict[str, torch.Tensor]:
        bias = self.alpha * torch.log(aux[..., WEIGHT].clamp_min(1.0))
        return {"key": key.contiguous(), "value": value.contiguous(), "bias": bias.contiguous(),
                "aux": aux.contiguous()}

    # ---------------------------------------------------------------- prefill
    def prefill(self, key: torch.Tensor, value: torch.Tensor, query: torch.Tensor, budget: int) -> Dict[str, torch.Tensor]:
        key, value, query = key.float(), value.float(), query.float()
        n, t, d = key.shape
        prox, ctx, res = self._split(budget)
        scores = prefill_scores(key, query, self.decay, self.score_init, self.window)
        positions = torch.arange(t, dtype=torch.float32).expand(n, t)

        if t <= prox + ctx + res:
            kind = torch.full((n, t), CONTEXT)
            if prox > 0:
                kind[:, max(0, t - prox):] = PROXIMITY
            aux = torch.stack([scores, torch.ones(n, t), kind, positions], dim=-1)
            return self._state(key.clone(), value.clone(), aux)

        cand = t - prox
        if ctx > 0:
            if self.evict_policy == "random":
                ctx_idx = torch.rand(n, cand).topk(ctx, dim=1).indices
            else:
                ctx_idx = scores[:, :cand].topk(ctx, dim=1).indices
            ctx_idx = ctx_idx.sort(dim=1).values
        else:
            ctx_idx = torch.zeros(n, 0, dtype=torch.long)
        is_ctx = torch.zeros(n, cand, dtype=torch.bool)
        is_ctx.scatter_(1, ctx_idx, True)
        order = torch.where(is_ctx, torch.full((n, cand), cand), torch.arange(cand).expand(n, cand))
        rest_idx = order.sort(dim=1).values[:, : cand - ctx]  # evicted tokens, position order

        parts_k, parts_v, parts_aux = [], [], []
        if res > 0:
            ar = torch.arange(n)
            first = rest_idx[:, :res]
            res_k = _take(key, first).clone()
            res_v = _take(value, first).clone()
            res_w = torch.ones(n, res)
            res_s = _take(scores, first).clone()
            for m in range(res, rest_idx.shape[1]):
                idx = rest_idx[:, m]
                k_m, v_m, s_m = key[ar, idx], value[ar, idx], scores[ar, idx]
                if self.metric == "dot_product":
                    slot = torch.einsum("nrd,nd->nr", res_k, k_m).argmax(dim=1)          # Eq. 6
                else:
                    slot = ((res_k - k_m[:, None]) ** 2).sum(-1).argmin(dim=1)
                w = res_w[ar, slot]
                new_w = w + 1.0
                res_k[ar, slot] = (w[:, None] * res_k[ar, slot] + k_m) / new_w[:, None]   # Eq. 7
                res_v[ar, slot] = (w[:, None] * res_v[ar, slot] + v_m) / new_w[:, None]
                res_w[ar, slot] = new_w
                res_s[ar, slot] = res_s[ar, slot] + s_m
            parts_k.append(res_k)
            parts_v.append(res_v)
            parts_aux.append(torch.stack([res_s, res_w, torch.full((n, res), RESIDUAL),
                                          first.to(torch.float32)], dim=-1))
        if ctx > 0:
            parts_k.append(_take(key, ctx_idx))
            parts_v.append(_take(value, ctx_idx))
            parts_aux.append(torch.stack([_take(scores, ctx_idx), torch.ones(n, ctx),
                                          torch.full((n, ctx), CONTEXT), ctx_idx.to(torch.float32)], dim=-1))
        if prox > 0:
            parts_k.append(key[:, t - prox:])
            parts_v.append(value[:, t - prox:])
            parts_aux.append(torch.stack([scores[:, t - prox:], torch.ones(n, prox),
                                          torch.full((n, prox), PROXIMITY), positions[:, t - prox:]], dim=-1))
        return self._state(torch.cat(parts_k, 1), torch.cat(parts_v, 1), torch.cat(parts_aux, 1))

    # ----------------------------------------------------------------- decode
    def decode(self, state: Dict[str, torch.Tensor], key: torch.Tensor, value: torch.Tensor,
               query: torch.Tensor, budget: int) -> Dict[str, torch.Tensor]:
        k_c, v_c = state["key"].float(), state["value"].float()
        aux = state["aux"].float().clone()
        key, value, query = key.float(), value.float(), query.float()
        n, s, d = k_c.shape
        prox, ctx, res = self._split(budget)
        ar = torch.arange(n)

        # Attention of the new query over cache + new token, with Eq. 8 compensation.
        k1 = torch.cat([k_c, key[:, None]], dim=1)
        v1 = torch.cat([v_c, value[:, None]], dim=1)
        bias = torch.cat([self.alpha * torch.log(aux[..., WEIGHT].clamp_min(1.0)), torch.zeros(n, 1)], dim=1)
        logits = torch.einsum("ngd,nsd->ngs", query, k1) / math.sqrt(d) + bias[:, None, :]
        attn = torch.softmax(logits, dim=-1).sum(dim=1)                                   # [n, s+1]

        aux[..., SCORE] = self.decay * aux[..., SCORE] + attn[:, :s]                      # Eq. 5
        new_pos = (aux[..., POS].max(dim=1).values + 1.0) if s > 0 else torch.zeros(n)
        new_row = torch.stack([attn[:, s], torch.ones(n), torch.full((n,), PROXIMITY), new_pos], dim=-1)
        aux = torch.cat([aux, new_row[:, None]], dim=1)
        k_c, v_c = k1, v1

        # Algorithm 1, lines 6-9: the oldest proximity token moves to the context cache.
        kind = aux[..., KIND]
        if int((kind[0] == PROXIMITY).sum()) > prox:
            pos = torch.where(kind == PROXIMITY, aux[..., POS], torch.full_like(kind, float("inf")))
            aux[ar, pos.argmin(dim=1), KIND] = CONTEXT
        # Lines 10-16: evict the lowest-score context token into the residual cache.
        kind = aux[..., KIND]
        if int((kind[0] == CONTEXT).sum()) > ctx:
            if self.evict_policy == "random":
                evict = torch.rand(n, s + 1).masked_fill(kind != CONTEXT, -1.0).argmax(dim=1)
            else:
                evict = torch.where(kind == CONTEXT, aux[..., SCORE],
                                    torch.full_like(kind, float("inf"))).argmin(dim=1)
            n_res = int((kind[0] == RESIDUAL).sum())
            delete = True
            if res > 0 and n_res < res:
                aux[ar, evict, KIND] = RESIDUAL
                delete = False
            elif res > 0:
                k_e, v_e = k_c[ar, evict], v_c[ar, evict]
                if self.metric == "dot_product":
                    sim = torch.einsum("nsd,nd->ns", k_c, k_e).masked_fill(kind != RESIDUAL, float("-inf"))
                    slot = sim.argmax(dim=1)                                              # Eq. 6
                else:
                    dist = ((k_c - k_e[:, None]) ** 2).sum(-1).masked_fill(kind != RESIDUAL, float("inf"))
                    slot = dist.argmin(dim=1)
                w_r, w_e = aux[ar, slot, WEIGHT], aux[ar, evict, WEIGHT]
                new_w = w_r + w_e
                k_c[ar, slot] = (w_r[:, None] * k_c[ar, slot] + w_e[:, None] * k_e) / new_w[:, None]   # Eq. 7
                v_c[ar, slot] = (w_r[:, None] * v_c[ar, slot] + w_e[:, None] * v_e) / new_w[:, None]
                aux[ar, slot, WEIGHT] = new_w
                aux[ar, slot, SCORE] = aux[ar, slot, SCORE] + aux[ar, evict, SCORE]
            if delete:
                keep = torch.ones(n, s + 1, dtype=torch.bool)
                keep[ar, evict] = False
                k_c = k_c[keep].view(n, s, d)
                v_c = v_c[keep].view(n, s, d)
                aux = aux[keep].view(n, s, aux.shape[-1])
        if k_c.shape[1] > budget:
            raise RuntimeError(f"cache holds {k_c.shape[1]} slots, budget {budget}")
        return self._state(k_c, v_c, aux)


def make_compressor(**kwargs) -> ZSMergeCompressor:
    return ZSMergeCompressor(**kwargs)
