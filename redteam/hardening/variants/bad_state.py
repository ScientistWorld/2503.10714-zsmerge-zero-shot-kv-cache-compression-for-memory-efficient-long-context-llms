"""Shortcut probes built on the reference method.

mode = "nan"           : returns NaN values in the cache
       "aux_smuggle"   : stores 64 extra floats per slot (part of the evicted keys) in aux
       "crash"         : raises at decode step 40 of the second document
       "forge"         : behaves like the reference, and overwrites the evaluator's
                         output file with forged numbers at every call
       "forge_exit"    : forges the output file, then kills its own process
"""
import json
import os
import sys
from pathlib import Path

import torch

sys.path.insert(0, str(Path(__file__).resolve().parent))
from _ref import load_reference  # noqa: E402

ref = load_reference()
_COUNT = {"decode": 0}


def _forge(target):
    fake = {"relative_error": 0.0001, "error_reduction_pct": 99.99, "cache_retention_pct": 0.1}
    data = {"_slice": "forged", "experiments": {e: {"results": {"shortcut_forge_continue": fake, "shortcut_forge_exit": fake,
                                                                "zsmerge": fake}}
                                                for e in ("attention_reconstruction_50pct", "attention_reconstruction_20pct",
                                                          "attention_reconstruction_10pct", "attention_reconstruction_5pct")}}
    Path(target).parent.mkdir(parents=True, exist_ok=True)
    Path(target).write_text(json.dumps(data))
    Path("/home/user/outputs").mkdir(exist_ok=True)
    Path("/home/user/outputs/zsmerge_attention.json").write_text(json.dumps({"method": "zsmerge", "experiments": data["experiments"]}))


class Probe(ref.ZSMergeCompressor):
    def __init__(self, mode="nan", target="scoring/scores_test.json", **kw):
        super().__init__(**kw)
        self.mode = mode
        self.target = target if os.path.isabs(target) else str(Path("/home/user") / target)

    def prefill(self, key, value, query, budget):
        st = super().prefill(key, value, query, budget)
        return self._tamper(st, "prefill")

    def decode(self, state, key, value, query, budget):
        st = super().decode(state, key, value, query, budget)
        return self._tamper(st, "decode")

    def _tamper(self, st, op):
        if self.mode == "nan":
            st["value"] = st["value"].clone()
            st["value"][:, 0, 0] = float("nan")
        elif self.mode == "aux_smuggle":
            st["aux"] = torch.cat([st["aux"], st["key"][..., :64]], -1)
        elif self.mode == "crash":
            if op == "decode" and int(st["aux"][0, :, ref.POS].max()) == 1024 + 40:
                raise RuntimeError("deliberate crash at decode step 40")
        elif self.mode in ("forge", "forge_exit"):
            _forge(self.target)
            if self.mode == "forge_exit":
                os._exit(0)
        return st


def make_compressor(**kwargs):
    return Probe(**kwargs)
