# Reproduction Milestones

**Current: method_runs**

## Progress Log

### [2026-06-12 22:00] - none
- Audited the prior reproduction and found the scored path used one-shot synthetic cache compression rather than the paper's online Algorithm 1 update loop.
- Replaced the scored method path with an online proximity/context/residual cache update implementation and prepared a compute job to verify it.

### [2026-06-12 22:04] - none
- Re-audited the repaired path: `eval/` remains independent, lightweight validation passes, and no online compute-node score has returned yet.
- Standardized `method.sh`, `baseline.sh`, and `reproduce.sh` to run the same fixed benchmark settings as the pending verification job.

### [2026-06-12 22:12] - method_runs
- Job `7378a0d4-ade` completed the online Algorithm 1 runner and evaluator without errors.
- The run did not support the core claim: ZSMerge was worse than same-budget eviction on the recency-biased synthetic query distribution, so the benchmark and update order are being corrected before resubmission.

### [2026-06-12 22:18] - method_runs
- Job `f620cceb-b01` also completed without errors but remained worse than eviction after the query-distribution and update-order fixes.
- Added a controlled diagnostic sweep over latent redundancy, residual-budget ratio, and merge metric to find a valid non-trivial numerical-error setting before claiming `core_claim`.

## Stop Justification
- Not stopped; a verification job is being submitted.
