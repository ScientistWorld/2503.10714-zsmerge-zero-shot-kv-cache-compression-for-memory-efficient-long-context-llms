# Overview

- **Paper ID:** 2503.10714
- **Title:** ZSMerge: Zero-Shot KV Cache Compression for Memory-Efficient Long-Context LLMs
- **Domain:** Efficient long-context language-model inference
- **TL;DR:** ZSMerge compresses the KV cache during decoding by combining recency retention, contribution-based selection, residual token merging, and attention-score compensation.

## Short Summary

The paper addresses the linear memory growth of transformer KV caches during long-context inference. ZSMerge keeps a strict cache budget without retraining by retaining recent and high-contribution tokens while merging evicted tokens into residual slots. The reported results show lower attention approximation error than pure eviction and near-FullKV generation quality under aggressive cache budgets.

## This Benchmark

The paper's numerical error analysis (Fig. 4) on real KV caches: Qwen2.5-1.5B-Instruct reads 1024-token LongBench excerpts and decodes 128 more tokens; a cache manager must keep every attention head's cache within 50/20/10/5% of the prompt length, and the evaluator measures how far the decode-step attention outputs move from full-cache attention, relative to a same-budget eviction cache. See `briefing/evaluation.md`.

## Key Results (paper)

- Residual merging reduces attention-output approximation error over eviction by 89.1% / 60.5% / 43.8% / 37.4% at 50 / 20 / 10 / 5% cache (LLaMA2-7B).
- On XSum with LLaMA2-7B at 5% cache retention, ROUGE-1/2/L of 30.60/11.67/25.72 (FullKV 30.59/11.34/25.50).
- Bounded KV memory and up to 3x throughput at 54K tokens.

## Key Results (this benchmark, reference run)

- The reproduced method reduces decode-step attention error over same-budget eviction by about 12-16% at every budget on both slices (paper direction, smaller magnitude), on every one of the 16 test documents.
