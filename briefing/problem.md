# Problem Definition

## Research Question

Long-context autoregressive language models store a key-value cache whose memory use grows linearly with the number of processed tokens. The problem is to reduce the amount of retained KV-cache state during inference while preserving the model's attention outputs and downstream generation quality.

## Why It Matters

KV-cache growth is often the practical limit for long-context inference. A successful solution lets a fixed model process longer prompts or larger batches under the same memory budget without retraining the model.

## Success Criteria

A successful system must keep the active cache within a declared retention budget and produce attention or generation outputs close to the uncompressed model. Evaluation must include both benefit metrics, such as lower attention-output error or higher generation quality, and constraint metrics, such as the realized cache retention percentage.
