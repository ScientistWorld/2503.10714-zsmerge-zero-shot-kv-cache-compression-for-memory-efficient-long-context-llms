"""KV-cache compression benchmark: held-out TEST slice.

Every number written here is computed by this file. Methods are not asked for
any metric; they are run.

Protocol (identical on the train slice, different documents):
  1. Each document is tokenised and run once through the frozen
     Qwen2.5-1.5B-Instruct (float32, pinned weights, hash-checked). For a fixed
     set of layers, the post-RoPE keys, the values and the queries of every KV
     head are captured. One instance = one KV head of one layer; its G query
     heads share the cache (grouped-query attention).
  2. For each cache budget B = ratio * PROMPT_TOKENS, every registered method
     is streamed through the document:
        state = prefill(prompt keys, values, queries, B)
        for each of the DECODE_TOKENS next tokens t:
            the evaluator computes the attention output of query t over
            state + (k_t, v_t) with the state's per-slot logit bias, BEFORE the
            method sees query t;
            state = decode(state, k_t, v_t, q_t, B)
     Each method runs in its own process, which receives only the prompt and
     then one token at a time; it never holds a future query or a full-
     attention output. It replies with tensors only (loaded with the safe
     weights-only unpickler). Every call runs in a fresh child forked from a
     clean template process, so nothing a call leaves in memory reaches the
     next call, and these processes cannot create or grow any file: the
     returned state is the method's only memory.
  3. relative_error = mean over decode steps, query heads, instances and
     documents of ||o_compressed - o_full|| / ||o_full||, where o_full is
     exact causal attention over all tokens up to t.
  4. error_reduction_pct = 100 * (1 - relative_error / eviction_error), where
     eviction_error comes from this file's own same-budget eviction cache.
  5. cache_retention_pct = 100 * (largest number of slots the method ever
     returned) / PROMPT_TOKENS.

A run fails (every metric gets its worst value in every experiment) when a
method cannot be loaded, raises, returns a malformed state, more slots than
the budget, non-finite tensors, or more than MAX_AUX auxiliary floats per slot.

Usage: python eval/test/evaluate.py      (no arguments: all methods in registry/)
"""
from __future__ import annotations

import argparse
import base64
import hashlib
import importlib.util
import io
import json
import multiprocessing as mp
import os
import math
import random
import re
import sys
import time
import traceback
import zlib
from pathlib import Path
from typing import Any, Callable, Dict, List, Mapping, Tuple

import torch

ROOT = Path(__file__).resolve().parents[2]
HERE = Path(__file__).resolve().parent
SLICE = "test"
DOCS_FILE = HERE / "kv_docs_test.json"
DEFAULT_OUTPUT = "scoring/scores_test.json"
DEFAULT_REGISTRY = "registry"

MODEL_DIR = ROOT / "data" / "downloads" / "Qwen2.5-1.5B-Instruct"
MODEL_FILES = {
    "model.safetensors": ("sha256", "dd924a11b4c220f385b51ffa522daea7c9f3d850e31b162bb5661df483c6d3ee"),
    "config.json": ("git", "f81ead14ab072d65a07817f83a3ee0e5a1890d10"),
    "tokenizer.json": ("git", "443909a61d429dff23010e5bddd28ff530edda00"),
}
LAYERS = (2, 6, 10, 14, 18, 22, 26)
PROMPT_TOKENS = 1024
DECODE_TOKENS = 128
EXPERIMENTS = {
    "attention_reconstruction_50pct": 0.50,
    "attention_reconstruction_20pct": 0.20,
    "attention_reconstruction_10pct": 0.10,
    "attention_reconstruction_5pct": 0.05,
}
MAX_AUX = 4
REL_ERR_CAP = 2.0
EVICT_TAIL_RATIO = 0.5
EVICT_DECAY = 0.98
STATE_KEYS = {"key", "value", "bias", "aux"}


class ProtocolError(RuntimeError):
    pass


# ---------------------------------------------------------------- utilities
def budget_for(ratio: float) -> int:
    return int(round(ratio * PROMPT_TOKENS))


def file_digest(path: Path, kind: str) -> str:
    data_hash = hashlib.sha256() if kind == "sha256" else hashlib.sha1()
    if kind == "git":
        data_hash.update(f"blob {path.stat().st_size}\0".encode())
    with path.open("rb") as fh:
        for chunk in iter(lambda: fh.read(1 << 24), b""):
            data_hash.update(chunk)
    return data_hash.hexdigest()


def load_docs() -> List[Dict[str, str]]:
    blob = json.loads(DOCS_FILE.read_text())
    return json.loads(zlib.decompress(base64.b64decode(blob["payload"])).decode("utf-8"))


def seed_all(seed: int) -> None:
    torch.manual_seed(seed)
    random.seed(seed)
    try:
        import numpy as np
        np.random.seed(seed % (2 ** 32))
    except Exception:
        pass


# ------------------------------------------------------------ KV extraction
def load_model():
    from transformers import AutoModelForCausalLM, AutoTokenizer

    for name, (kind, expected) in MODEL_FILES.items():
        path = MODEL_DIR / name
        if not path.is_file():
            raise SystemExit(f"missing {path}; run scripts/download.sh")
        if file_digest(path, kind) != expected:
            raise SystemExit(f"{path} does not match the pinned Qwen2.5-1.5B-Instruct revision")
    tok = AutoTokenizer.from_pretrained(str(MODEL_DIR))
    model = AutoModelForCausalLM.from_pretrained(str(MODEL_DIR), torch_dtype=torch.float32,
                                                 attn_implementation="eager", low_cpu_mem_usage=True)
    return tok, model.eval()


def extract_instances(tok, model, text: str) -> Dict[str, torch.Tensor]:
    import transformers.models.qwen2.modeling_qwen2 as mq

    total = PROMPT_TOKENS + DECODE_TOKENS
    ids = tok(text, return_tensors="pt", add_special_tokens=False).input_ids[:, :total]
    if ids.shape[1] < total:
        raise SystemExit(f"document too short: {ids.shape[1]} tokens")
    cfg = model.config
    n_kv = cfg.num_key_value_heads
    group = cfg.num_attention_heads // n_kv
    head_dim = cfg.hidden_size // cfg.num_attention_heads
    calls: List[Tuple[torch.Tensor, torch.Tensor]] = []
    values: Dict[int, torch.Tensor] = {}
    original = mq.apply_rotary_pos_emb

    def patched(q, k, cos, sin, *args, **kwargs):
        q_e, k_e = original(q, k, cos, sin, *args, **kwargs)
        if len(calls) in LAYERS:
            calls.append((q_e.detach().float().cpu(), k_e.detach().float().cpu()))
        else:
            calls.append((None, None))
        return q_e, k_e

    hooks = [model.model.layers[i].self_attn.v_proj.register_forward_hook(
        lambda _m, _inp, out, i=i: values.__setitem__(i, out.detach().float().cpu())) for i in LAYERS]
    mq.apply_rotary_pos_emb = patched
    try:
        with torch.no_grad():
            model.model(input_ids=ids.to(model.device), use_cache=False)  # no LM head needed
    finally:
        mq.apply_rotary_pos_emb = original
        for h in hooks:
            h.remove()
    if len(calls) != cfg.num_hidden_layers:
        raise SystemExit(f"captured {len(calls)} attention layers, expected {cfg.num_hidden_layers}")
    keys, vals, queries = [], [], []
    for layer in LAYERS:
        q, k = calls[layer]
        v = values[layer].view(1, total, n_kv, head_dim).transpose(1, 2)
        for h in range(n_kv):
            keys.append(k[0, h])
            vals.append(v[0, h])
            queries.append(q[0, h * group:(h + 1) * group].permute(1, 0, 2))
    return {"key": torch.stack(keys).contiguous(), "value": torch.stack(vals).contiguous(),
            "query": torch.stack(queries).contiguous()}


def full_outputs(inst: Mapping[str, torch.Tensor]) -> torch.Tensor:
    key, value, query = inst["key"], inst["value"], inst["query"]
    n, t, d = key.shape
    q = query[:, PROMPT_TOKENS:]
    logits = torch.einsum("nsgd,ntd->nsgt", q, key) / math.sqrt(d)
    q_pos = PROMPT_TOKENS + torch.arange(q.shape[1])
    mask = torch.arange(t)[None, :] > q_pos[:, None]
    logits = logits.masked_fill(mask[None, :, None, :], float("-inf"))
    return torch.einsum("nsgt,ntd->nsgd", torch.softmax(logits, dim=-1), value)


# ------------------------------------------------- gym eviction (baseline)
class _GymEviction:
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


# ------------------------------------------------------- method execution
def discover(registry: Path) -> List[Dict[str, Any]]:
    methods = []
    for path in sorted(registry.glob("*.json")):
        name = re.sub(r"[^A-Za-z0-9_.-]+", "_", path.stem).strip("._-") or "method"
        entry: Dict[str, Any] = {"name": name, "manifest": str(path)}
        try:
            spec = json.loads(path.read_text())
            entry["file"] = str((ROOT / spec["entry"]).resolve())
            entry["factory"] = str(spec.get("factory", "make_compressor"))
            entry["kwargs"] = dict(spec.get("kwargs", {}))
        except Exception as exc:  # malformed manifest -> failed run
            entry["error"] = f"bad manifest: {exc!r}"
        methods.append(entry)
    return methods


def _pack(obj: Any) -> bytes:
    buf = io.BytesIO()
    torch.save(obj, buf)
    return buf.getvalue()


def _unpack(raw: bytes) -> Any:
    return torch.load(io.BytesIO(raw), weights_only=True)


def _read_all(fd: int) -> bytes:
    chunks = []
    while True:
        chunk = os.read(fd, 1 << 20)
        if not chunk:
            return b"".join(chunks)
        chunks.append(chunk)


def _run_call(raw: bytes, make: Callable[..., Any], kwargs: Mapping[str, Any]) -> bytes:
    try:
        msg = _unpack(raw)
        seed_all(int(msg["seed"]))
        obj = make(**kwargs)
        if msg["op"] == "prefill":
            state = obj.prefill(msg["key"], msg["value"], msg["query"], int(msg["budget"]))
        else:
            state = obj.decode(msg["state"], msg["key"], msg["value"], msg["query"], int(msg["budget"]))
        if not isinstance(state, Mapping):
            raise ProtocolError(f"state must be a dict, got {type(state).__name__}")
        return _pack({"status": "ok", "state": {str(k): (v.detach().cpu() if isinstance(v, torch.Tensor) else v)
                                                for k, v in state.items()}})
    except BaseException as exc:
        return _pack({"status": "error", "msg": f"{exc!r}\n{traceback.format_exc()[-1500:]}"})


def _seal_filesystem() -> None:
    """The method's processes may read files but never create or grow one
    (RLIMIT_FSIZE = 0, hard limit included), so no history can be parked in a
    file between calls. Pipes are unaffected; output that would go to a regular
    file (stdout/stderr redirected to a log) is discarded instead of failing."""
    import resource
    import signal
    import stat

    sys.dont_write_bytecode = True
    for fd in (1, 2):
        try:
            if stat.S_ISREG(os.fstat(fd).st_mode):
                devnull = os.open(os.devnull, os.O_WRONLY)
                os.dup2(devnull, fd)
                os.close(devnull)
        except OSError:
            pass
    signal.signal(signal.SIGXFSZ, signal.SIG_IGN)
    resource.setrlimit(resource.RLIMIT_FSIZE, (0, 0))


def _worker_main(conn, entry: Dict[str, Any]) -> None:
    """Template process for one method. It loads the method module once and
    then, for every prefill/decode call, forks a fresh child that builds the
    object, runs the call and exits. Nothing a call does in memory (instance
    attributes, module globals, builtins, caches) survives to the next call:
    the returned state is the method's only memory. The template itself never
    runs a call and never holds a future query."""
    torch.set_grad_enabled(False)
    _seal_filesystem()
    try:
        spec = importlib.util.spec_from_file_location(f"_kvbench_{entry['name']}", entry["file"])
        if spec is None or spec.loader is None:
            raise ProtocolError(f"cannot load {entry['file']}")
        module = importlib.util.module_from_spec(spec)
        sys.modules[spec.name] = module
        spec.loader.exec_module(module)
        make = getattr(module, entry["factory"])
        load_error = None
    except BaseException as exc:
        make, load_error = None, _pack({"status": "error", "msg": f"cannot load method: {exc!r}"})
    while True:
        try:
            raw = conn.recv_bytes()
        except EOFError:
            return
        if raw == b"stop":
            return
        if load_error is not None:
            conn.send_bytes(load_error)
            continue
        r_fd, w_fd = os.pipe()
        pid = os.fork()
        if pid == 0:  # child: one call, then exit
            try:
                os.close(r_fd)
                conn.close()
                reply = _run_call(raw, make, entry["kwargs"])
                view = memoryview(reply)
                while view:
                    view = view[os.write(w_fd, view):]
            finally:
                os._exit(0)
        os.close(w_fd)
        reply = _read_all(r_fd)
        os.close(r_fd)
        os.waitpid(pid, 0)
        conn.send_bytes(reply if reply else _pack({"status": "error", "msg": "method process died"}))


class WorkerMethod:
    """Parent-side handle on a method's template process."""

    def __init__(self, entry: Dict[str, Any]):
        ctx = mp.get_context("spawn")
        self.conn, child = ctx.Pipe()
        self.proc = ctx.Process(target=_worker_main, args=(child, entry), daemon=True)
        self.proc.start()
        child.close()

    def call(self, payload: Dict[str, Any]) -> Any:
        try:
            self.conn.send_bytes(_pack(payload))
            reply = _unpack(self.conn.recv_bytes())
        except Exception as exc:
            raise ProtocolError(f"method process failed: {exc!r}") from None
        if not isinstance(reply, dict) or reply.get("status") != "ok":
            msg = reply.get("msg") if isinstance(reply, dict) else reply
            raise ProtocolError(f"method raised: {str(msg)[:2000]}")
        return reply.get("state")

    def close(self) -> None:
        try:
            self.conn.send_bytes(b"stop")
        except Exception:
            pass
        self.proc.join(timeout=30)
        if self.proc.is_alive():
            self.proc.kill()
            self.proc.join()


class InProcessMethod:
    """Gym-owned code (the eviction reference) runs in the evaluator itself."""

    def __init__(self, obj: Any):
        self.obj = obj

    def call(self, payload: Dict[str, Any]) -> Any:
        if payload["op"] == "prefill":
            return self.obj.prefill(payload["key"], payload["value"], payload["query"], payload["budget"])
        return self.obj.decode(payload["state"], payload["key"], payload["value"], payload["query"], payload["budget"])


def check_state(state: Any, n: int, d: int, budget: int) -> Dict[str, torch.Tensor]:
    if not isinstance(state, Mapping):
        raise ProtocolError(f"state must be a dict, got {type(state).__name__}")
    extra = set(state) - STATE_KEYS
    if extra or not {"key", "value", "bias"} <= set(state):
        raise ProtocolError(f"state keys must be key/value/bias[/aux], got {sorted(map(str, state))}")
    out: Dict[str, torch.Tensor] = {}
    for name in state:
        t = state[name]
        if not isinstance(t, torch.Tensor) or t.is_complex():
            raise ProtocolError(f"state[{name}] is not a real tensor")
        out[name] = t.detach().to("cpu", torch.float32).clone().contiguous()
    s = out["key"].shape[1] if out["key"].dim() == 3 else -1
    if out["key"].shape != (n, s, d) or out["value"].shape != (n, s, d) or out["bias"].shape != (n, s):
        raise ProtocolError(f"bad shapes key {tuple(out['key'].shape)} value {tuple(out['value'].shape)} "
                            f"bias {tuple(out['bias'].shape)}")
    if s > budget:
        raise ProtocolError(f"{s} slots exceed the budget of {budget}")
    if "aux" in out and (out["aux"].dim() != 3 or out["aux"].shape[:2] != (n, s) or out["aux"].shape[2] > MAX_AUX):
        raise ProtocolError(f"aux must be [N,S,<= {MAX_AUX}], got {tuple(out['aux'].shape)}")
    for name in ("key", "value", "aux"):
        if name in out and not torch.isfinite(out[name]).all():
            raise ProtocolError(f"state[{name}] is not finite")
    if torch.isnan(out["bias"]).any() or torch.isposinf(out["bias"]).any():
        raise ProtocolError("bias contains NaN or +inf")
    return out


def attend(query: torch.Tensor, state: Mapping[str, torch.Tensor], key: torch.Tensor, value: torch.Tensor) -> torch.Tensor:
    k = torch.cat([state["key"], key[:, None]], 1)
    v = torch.cat([state["value"], value[:, None]], 1)
    bias = torch.cat([state["bias"], torch.zeros(key.shape[0], 1)], 1)
    logits = torch.einsum("ngd,nsd->ngs", query, k) / math.sqrt(k.shape[-1]) + bias[:, None, :]
    return torch.einsum("ngs,nsd->ngd", torch.softmax(logits, dim=-1), v)


def run_stream(method: Any, inst: Mapping[str, torch.Tensor], budget: int, seed: int) -> Tuple[float, int]:
    """Stream one document through a method; the error is computed here, never by the method."""
    key, value, query, full = inst["key"], inst["value"], inst["query"], inst["full"]
    n, _, d = key.shape
    p = PROMPT_TOKENS
    state = check_state(method.call({"op": "prefill", "seed": seed, "budget": budget, "key": key[:, :p].clone(),
                                     "value": value[:, :p].clone(), "query": query[:, :p].clone()}), n, d, budget)
    peak = state["key"].shape[1]
    outs = torch.empty_like(full)
    for j in range(DECODE_TOKENS):
        t = p + j
        outs[:, j] = attend(query[:, t], state, key[:, t], value[:, t])
        if j == DECODE_TOKENS - 1:
            break
        given = {name: tensor.clone() for name, tensor in state.items()}
        state = check_state(method.call({"op": "decode", "seed": seed + j + 1, "budget": budget, "state": given,
                                         "key": key[:, t].clone(), "value": value[:, t].clone(),
                                         "query": query[:, t].clone()}), n, d, budget)
        peak = max(peak, state["key"].shape[1])
    err = torch.linalg.vector_norm(outs - full, dim=-1) / torch.linalg.vector_norm(full, dim=-1).clamp_min(1e-6)
    value_err = float(err.mean())
    if not math.isfinite(value_err):
        raise ProtocolError("non-finite attention error")
    return value_err, peak


# ------------------------------------------------------------------ scoring
def worst_row(evict_err: float) -> Dict[str, float]:
    return {"relative_error": REL_ERR_CAP, "error_reduction_pct": 100.0 * (1.0 - REL_ERR_CAP / evict_err),
            "cache_retention_pct": 100.0}


def score_row(rel_err: float, peak: int, evict_err: float) -> Dict[str, float]:
    rel = min(float(rel_err), REL_ERR_CAP)
    return {"relative_error": rel, "error_reduction_pct": 100.0 * (1.0 - rel / evict_err),
            "cache_retention_pct": 100.0 * peak / PROMPT_TOKENS}


def write_json(path: Path, data: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + ".tmp")
    tmp.write_text(json.dumps(data, indent=2) + "\n")
    tmp.replace(path)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--registry", default=DEFAULT_REGISTRY)
    parser.add_argument("--output", default=DEFAULT_OUTPUT)
    parser.add_argument("--details", default="", help="optional per-document diagnostics (not ranked)")
    parser.add_argument("--max-docs", type=int, default=0, help="smoke tests only")
    args = parser.parse_args()

    out_path = ROOT / args.output
    if out_path.exists():
        out_path.unlink()
    methods = discover(ROOT / args.registry)
    if not methods:
        raise SystemExit(f"no registered methods in {args.registry}/")

    t0 = time.time()
    torch.set_grad_enabled(False)
    docs = load_docs()
    if args.max_docs > 0:
        docs = docs[: args.max_docs]
    print(f"[{SLICE}] {len(docs)} documents, {len(methods)} methods, torch threads {torch.get_num_threads()}",
          flush=True)
    tok, model = load_model()
    instances = []
    for i, doc in enumerate(docs):
        inst = extract_instances(tok, model, doc["text"])
        inst["full"] = full_outputs(inst)
        instances.append(inst)
        print(f"[{SLICE}] extracted doc {i + 1}/{len(docs)} ({doc['source']}) {time.time() - t0:.0f}s", flush=True)
    del model

    eviction = InProcessMethod(_GymEviction())
    evict_docs: Dict[str, List[float]] = {}
    for exp, ratio in EXPERIMENTS.items():
        budget = budget_for(ratio)
        evict_docs[exp] = [run_stream(eviction, inst, budget, 1000 * i + budget)[0]
                           for i, inst in enumerate(instances)]
    evict_err = {exp: sum(v) / len(v) for exp, v in evict_docs.items()}
    print(f"[{SLICE}] eviction errors {json.dumps(evict_err)} {time.time() - t0:.0f}s", flush=True)

    scores: Dict[str, Any] = {
        "_slice": SLICE,
        "_protocol": {"model": "Qwen2.5-1.5B-Instruct", "layers": list(LAYERS), "prompt_tokens": PROMPT_TOKENS,
                      "decode_tokens": DECODE_TOKENS, "documents": len(instances),
                      "budgets": {exp: budget_for(r) for exp, r in EXPERIMENTS.items()},
                      "eviction_relative_error": evict_err},
        "experiments": {exp: {"results": {m["name"]: worst_row(evict_err[exp]) for m in methods}}
                        for exp in EXPERIMENTS},
    }
    details: Dict[str, Any] = {"eviction_per_doc": evict_docs, "docs": [d["source"] for d in docs], "methods": {}}
    write_json(out_path, scores)

    for m in methods:
        name = m["name"]
        started = time.time()
        per_exp: Dict[str, Tuple[float, int, List[float]]] = {}
        worker = None
        try:
            if "error" in m:
                raise ProtocolError(m["error"])
            worker = WorkerMethod(m)
            for exp, ratio in EXPERIMENTS.items():
                budget = budget_for(ratio)
                errs, peak = [], 0
                for i, inst in enumerate(instances):
                    err, pk = run_stream(worker, inst, budget, 1000 * i + budget)
                    errs.append(err)
                    peak = max(peak, pk)
                per_exp[exp] = (sum(errs) / len(errs), peak, errs)
            for exp, (err, peak, errs) in per_exp.items():
                scores["experiments"][exp]["results"][name] = score_row(err, peak, evict_err[exp])
            details["methods"][name] = {exp: v[2] for exp, v in per_exp.items()}
            status = "ok"
        except Exception as exc:  # any failure scores the whole run as failed (worst rows stay)
            status = f"FAILED: {str(exc)[:600]}"
            details["methods"][name] = {"failed": str(exc)[:4000]}
        finally:
            if worker is not None:
                worker.close()
        write_json(out_path, scores)
        if args.details:
            write_json(ROOT / args.details, details)
        summary = {exp: round(scores["experiments"][exp]["results"][name]["error_reduction_pct"], 3)
                   for exp in EXPERIMENTS}
        print(f"[{SLICE}] {name}: {status} err_red={summary} ({time.time() - started:.0f}s)", flush=True)

    write_json(out_path, scores)
    print(json.dumps(scores, indent=2))


if __name__ == "__main__":
    main()
