# Verification Report

## Initial Assessment

The workspace contained a working ZSMerge reproduction and passed `python validate.py --compare`, but the final bookkeeping had been lowered to `core_claim` even though existing artifacts supported additional cache-budget settings. The strict method-agnostic documentation also leaked the paper mechanism in `briefing/evaluation.md`, and the top-level evaluator was more method-specific than a reusable gym evaluator should be.

## Issues Found

- **Minor:** `briefing/evaluation.md` described the paper's specific cache operation in a method-agnostic file.
- **Minor:** `scoring/scores.json` only scored the 20% core experiment, leaving valid 10% and 5% artifact results unused and making `core_claim_plus` unsupported by the final scoring file.
- **Minor:** `eval/evaluate.py` used method-specific input names and result construction. It read artifacts, but future methods would have been easier to score with the train/test evaluator's artifact-discovery interface.
- **Cosmetic:** Scoring weights treated all four reference settings equally; after excluding the unsupported 50% setting from `scores.json`, the 20% core experiment did not receive the largest renormalized weight.

## Fixes Applied

- Rewrote the strict method-agnostic evaluation text to describe cache compression and same-budget eviction without exposing the paper's implementation details.
- Replaced `eval/evaluate.py` with a reusable artifact-discovery evaluator that scores every method output JSON found under `outputs/`, provided it follows the documented artifact format.
- Regenerated `scoring/scores.json` from existing output artifacts for 20%, 10%, and 5% cache retention. The 50% setting remains in `reference.json` only because the current artifact does not support the claim at that budget.
- Adjusted `reference.json` weights so the scored 20% core experiment has the largest importance after renormalization, with 10% and 5% as secondary fixed-budget checks.
- Updated `MILESTONES.md`, `CHECKLIST.md`, `PROGRESS.md`, and `action.yaml` to agree on `core_claim_plus`.

## Final Judgment

The workspace is ready for gym use with a clear limitation: it reproduces the paper's numerical attention-reconstruction claim on synthetic clustered KV tensors, not the full LLaMA2/XSum generation benchmark. The method implementation follows the paper's online cache lifecycle, evaluation is independent of `method/`, and scoring includes both benefit metrics and cache-capacity constraints. From-scratch agents can use the method-agnostic problem, data, and evaluation files without seeing the solution.

- Milestone: core_claim_plus
- Ready for gym use: yes
- Confidence: medium
- Key limitation: synthetic attention-reconstruction benchmark only; full 7B generation quality remains unreproduced.
