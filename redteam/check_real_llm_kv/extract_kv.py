"""Capture real post-RoPE queries/keys and values from Qwen2.5-1.5B-Instruct.

Text: the body of paper/2503.10714.md (first 512+32 tokens after the
introduction heading). Five layers x two KV heads (GQA: the first query head
of each KV group). Prefix of 512 tokens = the cache; queries 0..511 drive
the online cache update; queries 512..543 are the evaluation queries
(attending to the 512-token prefix only).
Output tensors use the synthetic benchmark's layout:
  key/value (B=layers, H=kv_heads, T, D), decode_queries (T, B, H, D),
  eval_queries (Q, B, H, D).
"""
import sys
import torch
import transformers.models.qwen2.modeling_qwen2 as mq
from transformers import AutoModelForCausalLM, AutoTokenizer

MODEL = "/home/user/data/downloads/Qwen2.5-1.5B-Instruct"
T, NQ = 512, 32
LAYERS = [3, 9, 15, 21, 27]
out_path = sys.argv[1]

torch.manual_seed(0)
tok = AutoTokenizer.from_pretrained(MODEL)
text = open("/home/user/paper/2503.10714.md").read()
start = text.find("# 1 Introduction")
ids = tok(text[max(start, 0):], return_tensors="pt").input_ids[:, : T + NQ]
assert ids.shape[1] == T + NQ, ids.shape
dev = "cuda" if torch.cuda.is_available() else "cpu"
model = AutoModelForCausalLM.from_pretrained(MODEL, torch_dtype=torch.bfloat16, attn_implementation="eager",
                                             low_cpu_mem_usage=True).to(dev).eval()
cfg = model.config
groups = cfg.num_attention_heads // cfg.num_key_value_heads
head_dim = cfg.hidden_size // cfg.num_attention_heads

qk = []
orig = mq.apply_rotary_pos_emb


def patched(q, k, cos, sin, *args, **kwargs):
    qe, ke = orig(q, k, cos, sin, *args, **kwargs)
    qk.append((qe.detach().float().cpu(), ke.detach().float().cpu()))
    return qe, ke


mq.apply_rotary_pos_emb = patched
vcap = {}
for i, layer in enumerate(model.model.layers):
    layer.self_attn.v_proj.register_forward_hook(
        lambda m, inp, out, i=i: vcap.__setitem__(i, out.detach().float().cpu()))
with torch.no_grad():
    model(ids.to(dev))
assert len(qk) == cfg.num_hidden_layers, len(qk)

keys, values, queries = [], [], []
for L in LAYERS:
    q, k = qk[L]
    v = vcap[L].view(1, T + NQ, cfg.num_key_value_heads, head_dim).transpose(1, 2)
    keys.append(k[0, :, :T])
    values.append(v[0, :, :T])
    queries.append(q[0, [g * groups for g in range(cfg.num_key_value_heads)]])
key = torch.stack(keys).contiguous()
value = torch.stack(values).contiguous()
Q = torch.stack(queries)  # B, H, T+NQ, D
decode_queries = Q[:, :, :T].permute(2, 0, 1, 3).contiguous()
eval_queries = Q[:, :, T:].permute(2, 0, 1, 3).contiguous()
torch.save({"key": key, "value": value, "decode_queries": decode_queries, "eval_queries": eval_queries,
            "layers": LAYERS, "tokens": ids.shape[1]}, out_path)
print("saved", out_path, key.shape, decode_queries.shape, eval_queries.shape)
