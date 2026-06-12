# Research Direction

## Research Problem

This benchmark concerns memory-efficient KV-cache management for autoregressive transformer inference. The scientific question is how to preserve long-context attention and generation behavior while storing and attending to fewer historical KV entries.

## Core Contribution

The paper's contribution is online, zero-shot cache compression during inference. Future improvements should operate in the same problem family: selecting, transforming, merging, weighting, or otherwise managing KV-cache states for a fixed pretrained causal language model.

## Approach Scope

Scientists may change token-importance scoring, budget allocation, residual aggregation, compensation terms, or online update rules. They may also add ablations or broader generation benchmarks, provided the fixed cache-budget evaluation remains intact.

## Out Of Bounds

Replacing the task with model fine-tuning, retrieval augmentation, prompt rewriting, model distillation, or using a larger language model is out of scope. These may improve outputs but do not answer the cache-management question. Methods that bypass the KV-cache constraint by recomputing full history or storing hidden full-cache state are also out of bounds.
