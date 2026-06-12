# Evaluation Targets

## Primary: attention_reconstruction

Tests whether a compressed KV cache preserves full-attention outputs under fixed cache budgets.
- **Metric**: `relative_error` (lower is better)
- **Metric**: `error_reduction_pct` versus pure eviction at the same budget (higher is better)
- **How to run**: `bash scripts/reproduce.sh`, then inspect `scoring/scores.json`

## Constraint: cache_budget

Tests whether the method respects the declared cache-retention budget rather than improving quality by keeping more tokens.
- **Metric**: `cache_retention_pct` (lower is better when quality is maintained)
- **How to run**: `bash scripts/evaluate.sh` after method artifacts exist

## Constraint: residual_capacity

Tracks the number of residual merge slots used so improvements cannot come solely from adding unbounded residual memory.
- **Metric**: `residual_slots` (lower is better for a fixed quality target)
- **How to run**: `bash scripts/evaluate.sh` after method artifacts exist
