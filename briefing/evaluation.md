# Evaluation

## Data

Real KV caches of Qwen2.5-1.5B-Instruct (float32, pinned revision, checked by
hash) on excerpts of LongBench documents (8 English tasks: government
reports, multi-document news, meeting transcripts, scientific papers,
narratives, multi-hop Wikipedia passages, code, few-shot trivia). For each
document: a 1024-token prompt followed by 128 decode tokens (teacher-forced
document text). Layers 2, 6, 10, 14, 18, 22, 26; both KV heads of each layer
give 14 instances per document, each shared by its 6 query heads.

- Train slice (visible): 16 documents, `data/kv_docs_train.json`,
  `scripts/evaluate_train.sh` -> `scoring/scores_train.json`
  (`scripts/evaluate.sh` -> `scoring/scores.json` is the same run).
- Test slice (hidden): 16 other documents from the same tasks, scored by
  `scripts/evaluate_test.sh` -> `scoring/scores_test.json`.

## Protocol

For each budget B = 50%, 20%, 10%, 5% of the 1024 prompt tokens
(512 / 205 / 102 / 51 slots) the evaluator streams every document through
every registered method:

```
state = prefill(key[N,1024,D], value[N,1024,D], query[N,1024,G,D], B)
for each of the 128 decode tokens t:
    o_t = attention(q_t over state + (k_t, v_t))      # computed by the evaluator
    state = decode(state, k_t[N,D], v_t[N,D], q_t[N,G,D], B)
```

`state` is a dict of float tensors: `key` [N,S,D], `value` [N,S,D],
`bias` [N,S] (added to the attention logits q.k/sqrt(D) of each slot; the
new token gets bias 0) and optionally `aux` [N,S,A] with A <= 4 floats of
per-slot bookkeeping. N = 14 independent instances; S <= B.

Rules enforced by the evaluator (any violation fails the whole run: worst
value in every metric of every experiment):
- S > B at any call, wrong shapes, non-finite key/value/aux, NaN or +inf
  bias, aux wider than 4, other keys, an exception, or a crashed process.
- Each method runs in its own process and receives only the prompt and then
  one token at a time. Every call runs in a fresh process forked from a clean
  template, so the returned state is the method's only memory between calls;
  keeping history anywhere else (files, other processes) is not allowed.
- Replies are tensors only.

## Metrics (per budget = per experiment)

- `relative_error` (lower is better): mean over decode steps, query heads,
  instances and documents of ||o_t - o_t_full|| / ||o_t_full||, where
  o_t_full is exact causal attention over all tokens up to t. Capped at 2.0
  (the failure value).
- `error_reduction_pct` (higher is better, primary): 100 * (1 -
  relative_error / eviction_error), where eviction_error is measured by the
  evaluator's own same-budget eviction cache (recent tokens plus the tokens
  with the highest decayed prefill/decode attention, the rest discarded) on
  the same inputs.
- `cache_retention_pct` (constraint, coefficient 0): 100 * largest S ever
  returned / 1024. It cannot exceed the budget (that fails the run).

Experiment weights: 50% 0.10, 20% 0.25, 10% 0.25, 5% 0.40.

## Baselines

- `eviction` (`baseline/eviction.py`): same-budget eviction, the comparison
  point of the error reduction (error reduction 0 by construction).
- `streaming` (`baseline/streaming.py`): 4 attention-sink tokens plus a
  sliding window of the most recent tokens.

## Registering a method

Add `registry/<name>.json`:

```json
{"entry": "path/to/your_method.py", "factory": "make_compressor", "kwargs": {}}
```

`make_compressor(**kwargs)` must return an object with
`prefill(key, value, query, budget)` and
`decode(state, key, value, query, budget)`, both returning a state dict as
above (torch tensors). Then run `bash scripts/evaluate_train.sh`; every
registered method is scored. `scripts/download.sh` fetches the model first.
