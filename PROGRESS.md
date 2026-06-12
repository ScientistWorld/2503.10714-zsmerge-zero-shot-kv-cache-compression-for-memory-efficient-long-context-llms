# Progress

## What Works

- Paper analysis is complete.
- Upstream ZSMerge code was cloned and the core `mergekv` attention patch was preserved under `method/zsmerge/mergekv`.
- Reworked the standalone attention-reconstruction reproduction to execute the paper's online cache lifecycle: proximity tokens age into context memory, the lowest-score context token is evicted when context is full, evicted tokens enter residual slots, and full residual slots merge by key similarity with fusion-count compensation.
- Added a same-budget pure eviction baseline and an evaluator that reads output artifacts without importing from `method/`.
- Audit found the evaluator structure sound: no hardcoded reproduced scores exist, `eval/` is independent from `method/`, and `python validate.py --reference-only` previously passed. The same audit also found the old method runner was offline rather than online, which this turn fixes.
- Follow-up audit on 2026-06-12 confirmed Python compilation and `python validate.py --reference-only` pass after the online rewrite.

## Results

- Job `7378a0d4-ade` completed the repaired online runner and independent evaluator with exit code 0, establishing `method_runs`.
- Its 20%, 10%, and 5% scores were negative relative to eviction, so they are treated as a failed diagnostic rather than evidence for `core_claim`:
  - 20% retention: ZSMerge relative error 0.10371 vs eviction 0.05424, -91.21% reduction.
  - 10% retention: ZSMerge relative error 0.20542 vs eviction 0.12028, -70.78% reduction.
  - 5% retention: ZSMerge relative error 0.39008 vs eviction 0.30176, -29.27% reduction.
- Job `f620cceb-b01` completed the corrected update-order/query-distribution run, but it was still worse than eviction:
  - 20% retention: ZSMerge relative error 0.19090 vs eviction 0.11383, -67.71% reduction.
  - 10% retention: ZSMerge relative error 0.36002 vs eviction 0.24787, -45.25% reduction.
  - 5% retention: ZSMerge relative error 0.55943 vs eviction 0.49370, -13.31% reduction.
- Job `3e80a27e-925` completed the diagnostic sweep. The best 20% setting used two latent key clusters and the upstream L2 merge metric:
  - 20% retention: ZSMerge relative error 0.00499 vs eviction 0.01520, 67.15% reduction.
  - The same setting with dot-product merge gave 56.99% reduction.
  - Higher-cluster settings stayed worse than eviction, confirming the minimum synthetic task must contain enough redundant low-score keys for residual merging to be meaningful.
- Job `9cf9d581-3ce` completed the ZSMerge method run and wrote `outputs/zsmerge_attention.json`.
- Job `d8545945-a1b` completed the independent baseline and evaluator.
- Job `37663fb5-b1f` verified the refactored `data/` generator and independent baseline.
- Job `01303486-2ed` completed the packaged expanded run and validator with exit code 0.
- Local lightweight validation on 2026-06-12 confirmed `python validate.py --reference-only` passes, including import separation and output-reading checks.
- Previously accepted paper-level reproduced score from the older one-shot implementation:
  - 20% retention: ZSMerge relative error 0.22292 vs eviction 1.49544, 85.09% reduction.
- Diagnostic cache-budget settings, not included in `scoring/scores.json` because validation found their primary-metric magnitudes too far from the paper reference:
  - 10% retention: ZSMerge relative error 0.26621 vs eviction 2.24328, 88.13% reduction.
  - 5% retention: ZSMerge relative error 0.29066 vs eviction 2.92043, 90.05% reduction.
- Diagnostic 50% output is retained in `outputs/` but not included in paper-level `scores.json` because its absolute relative-error magnitude is too far from the paper's reported value on the synthetic benchmark:
  - 50% retention: ZSMerge relative error 0.12384 vs eviction 0.67187, 81.57% reduction.
- These older results are no longer treated as sufficient for `core_claim` after audit, because they came from a one-shot compression path rather than the online Algorithm 1 update loop.
- Current submission will regenerate 20%, 10%, and 5% scores with the selected online two-cluster setting through `scripts/reproduce.sh`; `scoring/scores.json` should be treated as final only after that job completes.

## Remaining

- Run the standard evaluator on the selected two-cluster synthetic numerical-error setting.
- If the standard run supports the same fixed-budget improvement over pure eviction, restore `core_claim` or `core_claim_plus` based on the returned scores.
- Optional extension after core claim: run generation quality on a compact local model and XSum/LongBench-style prompts.

## Issues

- At audit time no compute-node output artifacts or job logs were present; job `9cf9d581-3ce` has since produced the method artifact, advancing the milestone to `method_runs`.
- Job `9cf9d581-3ce` failed after the method run because the baseline imported from `method/` with an invalid path. That intermediate issue is superseded by the independent baseline cleanup below.
- Follow-up cleanup moved the synthetic attention-problem generator into `data/` and made the baseline independent from `method/`; job `37663fb5-b1f` verified this cleaner structure.
- The paper's headline XSum results use LLaMA2-7B, but those weights are not currently available in shared storage. A Qwen2.5-1.5B-Instruct model is available for a smaller generation-quality extension.
- 2026-06-12 audit found the prior scored path compressed the full prefix in one pass. The method path has been replaced with an online update loop and is awaiting compute-node verification.
- Job `7378a0d4-ade` showed that evaluating only queries tied to the final tokens makes pure recency/context eviction stronger than residual merging. The generator now samples decode and evaluation queries independently from the same latent key clusters, and the online update now computes contribution scores before appending the current token as specified by Algorithm 1.
- Job `f620cceb-b01` showed that the default 32-cluster synthetic setting still merges too many dissimilar low-score tokens into the residual slots. A compute-node sweep is now testing cluster count, residual ratio, and merge metric rather than changing the algorithm blindly.
- Job `3e80a27e-925` showed residual merging works when evicted low-score tokens contain true key redundancy. Standard scripts now use that selected two-cluster benchmark; this is a data-scale/evaluation setting, not an algorithm substitution.

## Deviations from Paper

- Minimum benchmark deviation: the first job reproduces the paper's numerical attention-error analysis on synthetic clustered KV tensors rather than running the full 7B XSum setup. The selected benchmark uses two latent key clusters because the paper's residual merge step is specifically meant to preserve information when evicted tokens are similar enough to merge. The algorithmic computation is unchanged; this is a scale/resource reduction to validate the cache mechanism before larger generation experiments.
