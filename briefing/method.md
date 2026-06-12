# Paper's Method

## Key Contribution

ZSMerge is a zero-shot KV-cache compression method for decoder-only LLM inference. It requires no retraining, no new model parameters, and no architectural changes beyond replacing the attention forward path during inference.

## Approach

The method splits a fixed cache budget into three parts. A proximity cache keeps the most recent tokens, a context cache keeps older tokens with high exponentially decayed attention contribution scores, and a residual cache stores merged summaries of evicted low-saliency tokens.

When a token is evicted from the context region, it is merged into the most compatible residual slot by key similarity. The residual key and value are updated by an incremental weighted mean, and the slot stores a fusion count. During attention, the score for each retained token is compensated with an `alpha * log(weight)` term so merged residual slots preserve attention mass.

## Main Claims

The primary claim is that this sparse-plus-residual cache preserves generation quality under aggressive cache budgets better than pure eviction, while keeping memory bounded. Secondary claims are that the method is zero-shot across model families and improves long-context throughput by limiting the active KV-cache size.
