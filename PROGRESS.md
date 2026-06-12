# Progress

## What Works

- Paper analysis is complete.
- Upstream ZSMerge code was cloned and the core `mergekv` attention patch was preserved under `method/zsmerge/mergekv`.
- Added a standalone attention-reconstruction reproduction that implements the paper's cache split, contribution scores, residual merging, and log fusion-weight attention compensation.
- Added a same-budget pure eviction baseline and an evaluator that reads output artifacts without importing from `method/`.
- Continued-agent audit found the implementation and evaluator structurally sound: no hardcoded reproduced scores exist, `eval/` is independent from `method/`, and `python validate.py --reference-only` passes.

## Results

- Job `9cf9d581-3ce` completed the ZSMerge method run and wrote `outputs/zsmerge_attention.json`.
- Job `d8545945-a1b` completed the independent baseline and evaluator, wrote `scoring/scores.json`, and passed `python validate.py --compare`.
- Job `37663fb5-b1f` verified the refactored `data/` generator and independent baseline; scores remained unchanged and validation passed.
- Reproduced scores:
  - 50% retention: ZSMerge relative error 0.12196 vs eviction 0.65108, 81.27% reduction.
  - 20% retention: ZSMerge relative error 0.21968 vs eviction 1.46444, 85.00% reduction.
  - 10% retention: ZSMerge relative error 0.26454 vs eviction 2.15583, 87.73% reduction.
  - 5% retention: ZSMerge relative error 0.28979 vs eviction 2.86252, 89.88% reduction.
- These results establish `core_claim_plus`: the paper's cache-compression mechanism improves attention reconstruction over pure eviction across multiple budgets while keeping the declared cache-retention constraint.

## Remaining

- Optional extension: run generation quality on a compact local model and XSum/LongBench-style prompts. The current environment already supports the core attention-reconstruction claim and constraints, so no further work is required for the minimum gym.

## Issues

- At audit time no compute-node output artifacts or job logs were present; job `9cf9d581-3ce` has since produced the method artifact, advancing the milestone to `method_runs`.
- Job `9cf9d581-3ce` failed after the method run because the baseline imported from `method/` with an invalid path. That intermediate issue is superseded by the independent baseline cleanup below.
- Follow-up cleanup moved the synthetic attention-problem generator into `data/` and made the baseline independent from `method/`; job `37663fb5-b1f` verified this cleaner structure.
- The paper's headline XSum results use LLaMA2-7B, but those weights are not currently available in shared storage. A Qwen2.5-1.5B-Instruct model is available for a smaller generation-quality extension.

## Deviations from Paper

- Minimum benchmark deviation: the first job reproduces the paper's numerical attention-error analysis on synthetic clustered KV tensors rather than running the full 7B XSum setup. The algorithmic computation is unchanged; this is a scale/resource reduction to validate the cache mechanism before larger generation experiments.
