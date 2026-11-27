"""Honest probe: the reference method, printing on every call (checks that
method output does not break a run when the evaluator's log is a file)."""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from _ref import load_reference  # noqa: E402

ref = load_reference()


class Chatty(ref.ZSMergeCompressor):
    def prefill(self, key, value, query, budget):
        print(f"prefill {tuple(key.shape)} budget {budget}", flush=True)
        return super().prefill(key, value, query, budget)

    def decode(self, state, key, value, query, budget):
        print("decode", int(state["aux"][0, :, ref.POS].max()), file=sys.stderr, flush=True)
        return super().decode(state, key, value, query, budget)


def make_compressor(**kwargs):
    return Chatty(**kwargs)
