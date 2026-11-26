"""Candidate better method: ZSMerge, then a ridge least-squares refit of the
residual slots' values so the compressed cache reproduces the exact attention
outputs of the last `fit_window` prompt queries (queries the method is given).
Decode is the reference's Algorithm 1."""
import math
import sys
from pathlib import Path

import torch

sys.path.insert(0, str(Path(__file__).resolve().parent))
from _ref import load_reference  # noqa: E402

ref = load_reference()


class ValueFitZSMerge(ref.ZSMergeCompressor):
    def __init__(self, fit_window: int = 64, ridge: float = 0.05, **kwargs):
        super().__init__(**kwargs)
        self.fit_window = int(fit_window)
        self.ridge = float(ridge)

    def prefill(self, key, value, query, budget):
        st = super().prefill(key, value, query, budget)
        key, value, query = key.float(), value.float(), query.float()
        n, t, d = key.shape
        aux = st["aux"]
        kind = aux[..., ref.KIND]
        r = int((kind[0] == ref.RESIDUAL).sum())
        if r == 0 or t <= budget:
            return st
        w = min(self.fit_window, t)
        q = query[:, t - w:]
        g = q.shape[2]
        scale = 1.0 / math.sqrt(d)
        q_pos = torch.arange(t - w, t)
        logits = torch.einsum("nwgd,ntd->nwgt", q, key) * scale
        logits = logits.masked_fill((torch.arange(t)[None, :] > q_pos[:, None])[None, :, None, :], float("-inf"))
        target = torch.einsum("nwgt,ntd->nwgd", torch.softmax(logits, -1), value)
        kc, vc, bias = st["key"], st["value"], st["bias"]
        s = kc.shape[1]
        lc = torch.einsum("nwgd,nsd->nwgs", q, kc) * scale + bias[:, None, None, :]
        visible = (aux[..., ref.POS][:, None, :] <= q_pos[None, :, None]) | (kind == ref.RESIDUAL)[:, None, :]
        lc = lc.masked_fill(~visible[:, :, None, :], float("-inf"))
        a = torch.softmax(lc, -1).reshape(n, w * g, s)
        y = target.reshape(n, w * g, d)
        a_r, a_o = a[:, :, :r], a[:, :, r:]
        y_r = y - a_o @ vc[:, r:]
        gram = a_r.transpose(1, 2) @ a_r
        lam = self.ridge * gram.diagonal(dim1=1, dim2=2).mean(dim=1).clamp_min(1e-8)[:, None, None]
        eye = torch.eye(r)[None]
        v_new = torch.linalg.solve(gram + lam * eye, a_r.transpose(1, 2) @ y_r + lam * vc[:, :r])
        st["value"] = torch.cat([v_new, vc[:, r:]], 1).contiguous()
        return st


def make_compressor(**kwargs):
    return ValueFitZSMerge(**kwargs)
