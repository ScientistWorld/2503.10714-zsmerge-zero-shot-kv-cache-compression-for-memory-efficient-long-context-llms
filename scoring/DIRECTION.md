# Research Direction

## Research Problem

Memory-efficient KV-cache management for autoregressive transformer
inference: keep attention outputs close to the full cache while storing and
attending to a fixed, small number of cache slots, online, for a frozen
pretrained model.

## Core Contribution

The paper's contribution is online, zero-shot cache compression: which
tokens to keep, and what to do with the information in the tokens that do not
fit. Improvements should stay in this problem family.

## Approach Scope

In scope: token-importance scoring, budget allocation between cache regions,
merging or summarising evicted tokens, constructing new key/value vectors,
per-slot logit corrections, prefill-time compression that uses the prompt's
own queries, online update rules, and anything learned from the train slice or
public text that runs within the interface.

## Out Of Bounds

Fine-tuning or replacing the model, retrieval of evicted tokens from storage
outside the cache, recomputing history, keeping any state outside the
returned cache, using test documents, and anything that changes the
evaluator, the budgets, or the measurement.
