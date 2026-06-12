# Progress

## What Works

- Paper analysis is complete.
- Upstream ZSMerge code was cloned and the core `mergekv` attention patch was preserved under `method/zsmerge/mergekv`.
- Added a standalone attention-reconstruction reproduction that implements the paper's cache split, contribution scores, residual merging, and log fusion-weight attention compensation.
- Added a same-budget pure eviction baseline and an evaluator that reads output artifacts without importing from `method/`.
- Continued-agent audit found the implementation and evaluator structurally sound: no hardcoded reproduced scores exist, `eval/` is independent from `method/`, and `python validate.py --reference-only` passes.

## Results

- No compute-node results yet. The first submitted job will write `outputs/zsmerge_attention.json`, `outputs/eviction_attention.json`, and `scoring/scores.json`.

## Remaining

- Run the submitted attention-reconstruction benchmark and inspect whether residual merging reduces relative error versus eviction.
- If the smoke benchmark succeeds, extend to generation quality on a compact local model and XSum/LongBench-style prompts.

## Issues

- No compute-node output artifacts or job logs were present at audit time, so the milestone remains `none` until the smoke job completes successfully.
- The paper's headline XSum results use LLaMA2-7B, but those weights are not currently available in shared storage. A Qwen2.5-1.5B-Instruct model is available for a smaller generation-quality extension.

## Deviations from Paper

- Minimum benchmark deviation: the first job reproduces the paper's numerical attention-error analysis on synthetic clustered KV tensors rather than running the full 7B XSum setup. The algorithmic computation is unchanged; this is a scale/resource reduction to validate the cache mechanism before larger generation experiments.
