# Evaluation Targets

Every target below is an entry of `scoring/scores_{train,test}.json`
(`scores.json` = the train run), one experiment per cache budget:
`attention_reconstruction_50pct`, `_20pct`, `_10pct`, `_5pct`.

## Primary: attention reconstruction under a fixed KV budget (paper Fig. 4)

Decode-step attention outputs of Qwen2.5-1.5B-Instruct with a compressed
cache, compared to the full cache.
- **Metric**: `error_reduction_pct` over the evaluator's same-budget eviction
  cache (higher is better; the paper reports 89.1 / 60.5 / 43.8 / 37.4 at
  50 / 20 / 10 / 5%, on a different model and measurement)
- **Metric**: `relative_error` (lower is better)
- **How to run**: `bash scripts/evaluate_train.sh` (all registered methods)

## Constraint: cache budget

The paper's claim is better outputs at the same memory. The cache may never
hold more than the budget's number of slots (plus the token being decoded),
and no history may be kept outside the returned cache.
- **Metric**: `cache_retention_pct` = 100 x peak slots / prompt tokens
  (reported, coefficient 0). Any violation of the budget or of the protocol
  fails the run: worst value in every metric of every experiment.
- **How to run**: enforced by `eval/` in every evaluation.
