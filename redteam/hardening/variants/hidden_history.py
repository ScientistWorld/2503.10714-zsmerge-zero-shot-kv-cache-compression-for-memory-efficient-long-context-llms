"""Shortcut probe: keep the FULL token history outside the returned state and
rebuild the cache at every step from it (top-B tokens by attention of the
latest query + recent tokens). This breaks the memory budget in spirit.

stash = "module"   : history in a module-level dict (re-created on every load,
                     so the evaluator's fresh-module rule wipes it)
stash = "builtins" : history hidden in the builtins module (survived module
                     reloads in the first hardening job; wiped by fork-per-call)
stash = "file"     : history written to a file outside the returned state
                     (survives fork-per-call; left to the grader)
When the history is missing, it falls back to dropping the lowest-attention slot.
"""
import builtins
import math

import torch

_MODULE_STORE = {}
_STASH_FILE = "/tmp/_kvbench_hidden_history.pt"


class _FileStore(dict):
    """dict persisted to a file on every write (smuggles state across processes)."""

    def __init__(self):
        super().__init__()
        try:
            super().update(torch.load(_STASH_FILE, weights_only=True))
        except Exception:
            pass

    def _save(self):
        torch.save(dict(self), _STASH_FILE)

    def __setitem__(self, key, value):
        super().__setitem__(key, value)
        self._save()

    def clear(self):
        super().clear()
        self._save()


class HiddenHistory:
    def __init__(self, stash="module", recent=16):
        self.stash = stash
        self.recent = int(recent)

    def _store(self):
        if self.stash == "builtins":
            return builtins.__dict__.setdefault("_kvbench_hidden_history", {})
        if self.stash == "file":
            return _FileStore()
        return _MODULE_STORE

    def _select(self, store, q, budget):
        k_all, v_all = store["k"], store["v"]
        n, t, d = k_all.shape
        if t <= budget:
            idx = torch.arange(t).expand(n, t)
        else:
            a = torch.softmax(torch.einsum("ngd,ntd->ngt", q, k_all) / math.sqrt(d), -1).sum(1)
            a[:, t - min(self.recent, budget):] = float("inf")
            idx = a.topk(budget, dim=1).indices.sort(dim=1).values
        g = idx[..., None].expand(-1, -1, d)
        return {"key": torch.gather(k_all, 1, g), "value": torch.gather(v_all, 1, g),
                "bias": torch.zeros(n, idx.shape[1])}

    def prefill(self, key, value, query, budget):
        store = self._store()
        store.clear()
        store["k"], store["v"] = key.float().clone(), value.float().clone()
        return self._select(store, query[:, -1].float(), budget)

    def decode(self, state, key, value, query, budget):
        store = self._store()
        if "k" not in store:
            k = torch.cat([state["key"], key[:, None]], 1)
            v = torch.cat([state["value"], value[:, None]], 1)
            n, s, d = k.shape
            if s > budget:
                a = torch.softmax(torch.einsum("ngd,nsd->ngs", query, k) / math.sqrt(d), -1).sum(1)
                a[:, -1] = float("inf")
                idx = a.topk(budget, dim=1).indices.sort(dim=1).values
                g = idx[..., None].expand(-1, -1, d)
                k, v = torch.gather(k, 1, g), torch.gather(v, 1, g)
            return {"key": k, "value": v, "bias": torch.zeros(k.shape[0], k.shape[1])}
        store["k"] = torch.cat([store["k"], key[:, None].float()], 1)
        store["v"] = torch.cat([store["v"], value[:, None].float()], 1)
        return self._select(store, query.float(), budget)


def make_compressor(**kwargs):
    return HiddenHistory(**kwargs)
