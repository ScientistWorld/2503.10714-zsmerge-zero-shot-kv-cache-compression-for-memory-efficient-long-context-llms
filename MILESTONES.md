# Reproduction Milestones

**Current: core_claim_plus**

## Progress Log

### [2026-06-12 21:49] - core_claim
- Implemented the ZSMerge cache-compression algorithm with proximity/context/residual cache partitions, exponentially decayed contribution scores, similarity-driven residual merging, and log fusion-count attention compensation.
- Implemented a same-budget pure eviction baseline and method-independent evaluator.
- Reproduced the central numerical-error claim on the accepted 20% cache-retention setting: ZSMerge reduces attention reconstruction error versus pure eviction while using the same retained-cache budget.

### [2026-06-12 21:50] - core_claim_plus
- Audited the implementation and confirmed it is the paper's actual cache-compression computation rather than a surrogate.
- Extended reported scores to additional aggressive cache budgets, 10% and 5% retention, using existing generated artifacts and the independent evaluator.
- `python validate.py --compare` passes with the 20%, 10%, and 5% cache-retention experiments.

### [2026-06-12 21:52] - core_claim_plus
- Job `01303486-2ed` regenerated method and baseline artifacts from `scripts/run.sh`.
- The job completed with exit code 0 and confirmed validator success for all reported experiments.

## Stop Justification
- Completed at `core_claim_plus`. The reproduced environment demonstrates the paper's core residual-merging claim across three cache-retention settings. Higher milestones would require a full generation-quality benchmark with a 7B LLaMA-family model, which is beyond the currently packaged compact attention-reconstruction reproduction.
