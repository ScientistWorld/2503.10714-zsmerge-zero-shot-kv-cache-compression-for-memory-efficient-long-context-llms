"""Variant: Algorithm 1 run online from the first prompt token (the previous
gym's regime): no prefill-attention initialisation (App. B), the prompt is fed
token by token through the decode rule."""
import sys
from pathlib import Path

import torch

sys.path.insert(0, str(Path(__file__).resolve().parent))
from _ref import load_reference  # noqa: E402

ref = load_reference()


class OnlinePrefillZSMerge(ref.ZSMergeCompressor):
    def prefill(self, key, value, query, budget):
        key, value, query = key.float(), value.float(), query.float()
        n, t, d = key.shape
        state = {"key": key.new_zeros(n, 0, d), "value": key.new_zeros(n, 0, d),
                 "bias": key.new_zeros(n, 0), "aux": key.new_zeros(n, 0, 4)}
        for i in range(t):
            state = self.decode(state, key[:, i], value[:, i], query[:, i], budget)
        return state


def make_compressor(**kwargs):
    return OnlinePrefillZSMerge(**kwargs)
