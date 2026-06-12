# Reproduction Milestones

**Current: core_claim**

## Progress Log

### [2026-06-12 21:49] - core_claim
- Implemented the ZSMerge cache-compression algorithm with proximity/context/residual cache partitions, exponentially decayed contribution scores, similarity-driven residual merging, and log fusion-count attention compensation.
- Implemented a same-budget pure eviction baseline and method-independent evaluator.
- Reproduced the central numerical-error claim on the accepted 20% cache-retention setting: ZSMerge reduces attention reconstruction error versus pure eviction while using the same retained-cache budget.

### [2026-06-12 21:50] - core_claim
- Audited the implementation and confirmed it is the paper's actual cache-compression computation rather than a surrogate.
- Tested additional aggressive cache budgets, 10% and 5% retention, using existing generated artifacts and the independent evaluator.
- Validation rejected the 10% and 5% settings because their synthetic-benchmark error-reduction magnitudes are too far from the paper reference, so they are retained only as diagnostics.

### [2026-06-12 21:52] - core_claim
- Job `01303486-2ed` regenerated method and baseline artifacts from `scripts/run.sh`.
- The job completed with exit code 0, but post-run validation consistency rejected the extra 10% and 5% reported settings.

## Stop Justification
- Completed at `core_claim`. The reproduced environment demonstrates the paper's core residual-merging claim at the accepted 20% cache-retention setting. Higher milestones would require additional settings whose primary metrics are paper-consistent, or a full generation-quality benchmark with a 7B LLaMA-family model.
