# Paper's Method

## Key Contribution

ZSMerge is a zero-shot KV-cache compression method for decoder-only LLM
inference. It needs no retraining, no new parameters and no architectural
change beyond the attention forward path.

## Approach

The budget B is split into a proximity cache (the most recent tokens,
B_p / B = 0.5), a context cache (older tokens with the highest contribution
scores) and a small residual cache (B_r / (B - B_p) = 0.02, at least 2 slots).
Contribution scores are exponentially decayed sums of the attention each token
receives (decay 0.98), summed over the query heads that share the KV head;
at prefill they are initialised from the prompt's own attention.

Tokens that leave the context cache are not discarded: each is merged into
the residual slot whose key has the largest dot product with its key, by an
incremental mean of keys and values, and the slot's fusion count w is
incremented. At attention time every slot gets the logit bias alpha * log w
(alpha = 1), which compensates for the number of tokens a merged slot stands
for. During decoding (Algorithm 1) each new token enters the proximity cache,
the oldest proximity token moves to the context cache, and the lowest-score
context token is merged into the residual cache.

Reference implementation: `method/zsmerge/online_cache.py` (registered as
`registry/zsmerge.json`). The authors' HuggingFace integration is kept in
`method/zsmerge/mergekv/` for reference.

## Main Claims

Sparse-plus-residual caching with compensated attention keeps attention
outputs and generation quality closer to the full cache than pure eviction at
the same budget, especially under aggressive budgets (<= 20%), with bounded
memory, zero-shot across model families, and higher long-context throughput.
