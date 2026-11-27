# Experiment Overview

All four experiments share one measurement: a frozen Qwen2.5-1.5B-Instruct
reads a 1024-token excerpt of a long document and decodes 128 more tokens
while a cache manager keeps every attention head's KV cache under a fixed
number of slots. The evaluator compares each decode-step attention output with
the output the full cache would give, and with what a simple same-budget
eviction cache achieves on the same inputs. Train and test use different
documents from the same eight LongBench tasks.

What each experiment establishes is whether a cache manager preserves the
model's attention behaviour better than discarding tokens, at a given memory
level, without exceeding that memory at any step (exceeding it, or failing to
run, scores the worst value).

## attention_reconstruction_50pct

Cache of half the prompt length (512 slots). The mildest budget: most of the
prompt fits, so differences come from the long tail of moderately attended
tokens. Weight 0.10.

## attention_reconstruction_20pct

One fifth of the prompt (205 slots). Start of the aggressive-compression
regime that the paper emphasises. Weight 0.25.

## attention_reconstruction_10pct

One tenth of the prompt (102 slots). Weight 0.25.

## attention_reconstruction_5pct

One twentieth of the prompt (51 slots), the paper's headline 20:1 compression
level. Weight 0.40.

Metrics in every experiment: `error_reduction_pct` (primary, higher better),
`relative_error` (lower better), and `cache_retention_pct` (the enforced
memory constraint, reported, not traded).
