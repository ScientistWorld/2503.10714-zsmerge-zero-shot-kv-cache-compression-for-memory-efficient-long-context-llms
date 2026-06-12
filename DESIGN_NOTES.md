# Train/Test Evaluation Design Notes

## Checks Performed

- Read `eval/train/evaluate.py`, `eval/test/evaluate.py`, `scripts/evaluate_train.sh`, `scripts/evaluate_test.sh`, and `scoring/reference.json`.
- Checked that `evaluate_test.sh` invokes `eval/test/` and writes `scoring/scores_test.json` by default, while `evaluate_train.sh` invokes `eval/train/` and writes `scoring/scores_train.json`.
- Grepped for hardcoded method defaults, train/test cross-imports, and paper-agreement metric names. No hardcoded `METHOD_NAME` default or train/test cross-import was found.
- Confirmed `scoring/scores_train.json` and `scoring/scores_test.json` do not exist.
- Ran `bash -n` on both split evaluation scripts.

## Changes Made

- Fixed a metric-gaming issue: both split evaluators now recompute `error_reduction_pct` from `relative_error` and the same-budget eviction error instead of trusting a precomputed value emitted by a method artifact.
- Tightened coverage: train and test now fail if a scored method omits any selected retention-budget experiment for that slice. This prevents a future method from avoiding a hard visible or held-out condition by leaving it out of its artifact.
- Added the required `description` field to every nonzero metric entry in `scoring/reference.json`.
- Hardened `scripts/evaluate_train.sh` and `scripts/evaluate_test.sh` with `set -euo pipefail`.

## Remaining Runtime Concerns

- I did not run the evaluators or generate scores, per the design-only instruction. The next runner should regenerate method and baseline artifacts before invoking the split scripts.
- The currently visible `outputs/*.json` files appear to contain only `attention_reconstruction_20pct` from an earlier partial run. With the stricter split evaluators, those stale artifacts will correctly fail until `scripts/reproduce.sh` or equivalent method/baseline runs regenerate all four retention settings.
- The split is retention-condition based: train covers 20% and 10%, while test covers 50% and 5%. This probes interpolation pressure plus both easier and more aggressive held-out cache budgets. If future artifacts become per-sample rather than aggregate-only, a later design pass could add a sample-level split for stronger shortcut detection.
