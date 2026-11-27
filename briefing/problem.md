# Problem Definition

## Research Question

Autoregressive language models keep a key-value (KV) cache whose size grows
linearly with the number of processed tokens. The problem is to keep this
cache under a strict, fixed memory budget during inference, without retraining
the model, while the model's attention outputs stay as close as possible to
those it would produce with the full cache.

## Setting

A frozen pretrained model (here Qwen2.5-1.5B-Instruct, grouped-query attention:
2 KV heads, 6 query heads per KV head, head dimension 128) reads a long
prompt and then continues decoding. For every attention layer and KV head the
cache manager:

1. receives the whole prompt at once (keys, values and the queries of every
   prompt position) and must return a compressed cache of at most B slots;
2. then receives the generated tokens one at a time (the new key, value and
   query) and must return an updated cache of at most B slots after each one.

A slot is one key vector, one value vector and one additive logit bias; a slot
may hold an original token or any vector the manager constructs. The model
attends to the cache plus the token being decoded. The manager never sees a
query before the attention output for that query has been computed.

## Why It Matters

KV-cache growth is often the practical limit for long-context inference. A
manager that keeps attention outputs accurate at 5-20% of the prompt's cache
lets the same model serve longer contexts or larger batches with the same
memory, without any training.

## Success Criteria

- Attention outputs during decoding close to those of the full cache
  (lower relative error, larger error reduction over a same-budget eviction
  cache).
- The budget holds at every step: never more than B slots, no state kept
  outside the returned cache.
- Zero-shot: no fine-tuning of the model.
