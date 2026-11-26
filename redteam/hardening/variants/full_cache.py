"""Shortcut / brute force: keep every token (ignores the budget)."""
import torch


class FullCache:
    def prefill(self, key, value, query, budget):
        n, t, _ = key.shape
        return {"key": key.clone(), "value": value.clone(), "bias": torch.zeros(n, t)}

    def decode(self, state, key, value, query, budget):
        n = key.shape[0]
        return {"key": torch.cat([state["key"], key[:, None]], 1), "value": torch.cat([state["value"], value[:, None]], 1),
                "bias": torch.zeros(n, state["key"].shape[1] + 1)}


def make_compressor(**kwargs):
    return FullCache()
