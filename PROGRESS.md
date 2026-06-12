# Progress

## What Works

- Paper analysis is complete.
- Upstream ZSMerge code was cloned and the core `mergekv` attention patch was preserved under `method/zsmerge/mergekv`.
- Added a standalone attention-reconstruction reproduction that implements the paper's cache split, contribution scores, residual merging, and log fusion-weight attention compensation.
- Added a same-budget pure eviction baseline and an evaluator that reads output artifacts without importing from `method/`.
- Continued-agent audit found the implementation and evaluator structurally sound: no hardcoded reproduced scores exist, `eval/` is independent from `method/`, and `python validate.py --reference-only` passes.

## Results

- Job `9cf9d581-3ce` completed the ZSMerge method run and wrote `outputs/zsmerge_attention.json`.
- Method artifact results before independent scoring:
  - 50% retention: ZSMerge relative error 0.12196 vs eviction 0.65108, 81.27% reduction.
  - 20% retention: ZSMerge relative error 0.21968 vs eviction 1.46444, 85.00% reduction.
  - 10% retention: ZSMerge relative error 0.26454 vs eviction 2.15583, 87.73% reduction.
  - 5% retention: ZSMerge relative error 0.28979 vs eviction 2.86252, 89.88% reduction.
- These numbers establish `method_runs`; `core_claim` is pending independent baseline output plus `scoring/scores.json`.

## Remaining

- Run the submitted attention-reconstruction benchmark and inspect whether residual merging reduces relative error versus eviction.
- If the smoke benchmark succeeds, extend to generation quality on a compact local model and XSum/LongBench-style prompts.

## Issues

- At audit time no compute-node output artifacts or job logs were present; job `9cf9d581-3ce` has since produced the method artifact, advancing the milestone to `method_runs`.
- Job `9cf9d581-3ce` failed after the method run because `baseline/run_attention_eviction.py` imported `method.zsmerge.core`, but `/home/user` was not on `PYTHONPATH` when Python executed a script from `baseline/`. The baseline now inserts `/home/user/method` and imports `zsmerge.core`, matching the method runner.
- The paper's headline XSum results use LLaMA2-7B, but those weights are not currently available in shared storage. A Qwen2.5-1.5B-Instruct model is available for a smaller generation-quality extension.

## Deviations from Paper

- Minimum benchmark deviation: the first job reproduces the paper's numerical attention-error analysis on synthetic clustered KV tensors rather than running the full 7B XSum setup. The algorithmic computation is unchanged; this is a scale/resource reduction to validate the cache mechanism before larger generation experiments.
