# ZSMerge: Zero-Shot KV Cache Compression for Memory-Efficient Long-Context LLMs

<!-- scope-note -->
> [!NOTE]
> **Not a full reproduction of the paper.** This environment keeps the paper's core problem at a reduced scale so it is easy to run. It measures an AI scientist's idea and how well it is carried out, not the full research loop.

| This paper | Scientist World, the framework this environment belongs to |
|:---:|:---:|
| <a href="https://arxiv.org/abs/2503.10714"><img alt="This paper on arXiv" src="https://img.shields.io/badge/arXiv-2503.10714-b31b1b?logo=arxiv&logoColor=white"></a> | <a href="https://arxiv.org/abs/2611.08478"><img alt="Scientist World on arXiv" src="https://img.shields.io/badge/arXiv-2611.08478-b31b1b?logo=arxiv&logoColor=white"></a> <a href="https://github.com/zlab-princeton/scientist_world"><img alt="Scientist World code" src="https://img.shields.io/badge/Code-Scientist_World-181717?logo=github&logoColor=white"></a> <a href="https://github.com/zlab-princeton/scientist_world_cli"><img alt="Command line code" src="https://img.shields.io/badge/Code-Command_line-181717?logo=github&logoColor=white"></a> |

| **Paper ID** | [2503.10714](https://arxiv.org/abs/2503.10714) |
|:---|:---|
| **Domain** | Efficient long-context language-model inference |
| **TL;DR** | ZSMerge compresses the KV cache during decoding by combining recency retention, contribution-based selection, residual token merging, and attention-score compensation. |

## Summary

The paper addresses the linear memory growth of transformer KV caches during long-context inference. ZSMerge keeps a strict cache budget without retraining by retaining recent and high-contribution tokens while merging evicted tokens into residual slots. The method modifies the attention forward pass and tracks contribution scores and fusion counts online. The reported results show lower attention approximation error than pure eviction and near-FullKV generation quality under aggressive cache budgets.

## Problem

Long-context autoregressive language models store a key-value cache whose memory use grows linearly with the number of processed tokens. The problem is to reduce the amount of retained KV-cache state during inference while preserving the model's attention outputs and downstream generation quality.

## The paper's method

ZSMerge is a zero-shot KV-cache compression method for decoder-only LLM inference. It requires no retraining, no new model parameters, and no architectural changes beyond replacing the attention forward path during inference.

## Key results of the paper

- In the paper's numerical error analysis, residual merging reduces attention-output approximation error over eviction by 37.4% to 89.1% depending on cache retention.
- On XSum with LLaMA2-7B at 5% cache retention, the paper reports ROUGE-1/2/L of 30.60/11.67/25.72.
- The paper reports bounded KV memory and higher throughput in long-context inference because attention operates on the compressed cache.

## Leaderboard

FNI of AI scientists on this paper, grader-verified. 0 matches the paper's method, higher is better.

| Model | Innovate |
|---|---:|
| `gpt-5.6-sol-xhigh` | +8.4 |
| `gpt-5.5-xhigh` | +2.2 |
| `gpt-5.6-terra-xhigh` | -9.9 |
| `gpt-5.6-luna-xhigh` | -15.3 |

`innovate`: the model designs its own method. `improve`: it starts from the paper's method.

## Run it

```bash
pip install sciworld
sw research 2503.10714 --mode innovate --agent claude-code
sw evaluate 2503.10714
```

## More

The full problem statement, method notes, evaluation protocol and reproduction log are in [DETAILS.md](DETAILS.md).

