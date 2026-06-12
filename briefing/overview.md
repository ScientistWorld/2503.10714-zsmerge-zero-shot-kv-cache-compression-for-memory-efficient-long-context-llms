# Overview

- **Paper ID:** 2503.10714
- **Title:** ZSMerge: Zero-Shot KV Cache Compression for Memory-Efficient Long-Context LLMs
- **Domain:** Efficient long-context language-model inference
- **TL;DR:** ZSMerge compresses the KV cache during decoding by combining recency retention, contribution-based selection, residual token merging, and attention-score compensation.

## Short Summary

The paper addresses the linear memory growth of transformer KV caches during long-context inference. ZSMerge keeps a strict cache budget without retraining by retaining recent and high-contribution tokens while merging evicted tokens into residual slots. The method modifies the attention forward pass and tracks contribution scores and fusion counts online. The reported results show lower attention approximation error than pure eviction and near-FullKV generation quality under aggressive cache budgets.

## Key Results

- In the paper's numerical error analysis, residual merging reduces attention-output approximation error over eviction by 37.4% to 89.1% depending on cache retention.
- On XSum with LLaMA2-7B at 5% cache retention, the paper reports ROUGE-1/2/L of 30.60/11.67/25.72.
- The paper reports bounded KV memory and higher throughput in long-context inference because attention operates on the compressed cache.
