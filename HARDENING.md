# HARDENING: ZSMerge KV-cache gym

Iteration 11. Inputs: `REDTEAM.md` (no `REVIEW.md` existed). Everything below
comes from three CPU jobs: `4923ee0a-5e5` (job 1, cancelled after the test
checks; results in `redteam/hardening/job1/`), `875cd8c1-1a5` (job 2, final
code minus the file seal; reference scores, `redteam/hardening/summary_*.md`),
and `4a85801c-fce` (seal check: `redteam/hardening/logs/seal_*.log`).

## What was wrong (REDTEAM.md) and what replaced it

The red team showed that the hidden test copied numbers the agent wrote, had
no range checks, measured on two-cluster synthetic data where three clearly
worse cache policies outranked the paper's method, was not hidden (same
instance as train), and shipped a reference that could not run (`core.py`
deleted by a `core.*` cleanup). Small patches could not fix the data problem,
so the test was rebuilt around the paper's own measurement on real data:

| | before | after |
|---|---|---|
| Data | 2-cluster Gaussian keys/values, seed 7, 256 tokens | Real Qwen2.5-1.5B-Instruct KV caches (post-RoPE keys, values, all 6 query heads per KV head, 7 layers x 2 KV heads) of LongBench documents (the paper's benchmark), 1024-token prompt + 128 decode tokens. Train: 16 documents (`data/kv_docs_train.json`); test: 16 other documents of the same 8 tasks, only in `eval/test/` (compressed). Model files hash-checked. |
| Who computes the score | the method wrote `relative_error`, `cache_retention_pct`, `residual_slots` and even the eviction error into `outputs/*.json` | the evaluator runs every method registered in `registry/*.json` (prefill + 128 decode calls per document and budget) and computes every attention output, error, eviction reference and retention itself. Nothing a method writes is read. |
| Hidden inputs | test instance = train instance, generator and seed public | test documents hidden; the method process receives only the prompt, then one token at a time; it never holds a future query or a full-attention output (answers are computed in the parent after the state for that step is fixed) |
| Method isolation | none | own process per method; replies are tensors only (weights-only unpickler); every call runs in a fresh child forked from a clean template (no in-memory state survives a call); the method's processes cannot create or grow files (RLIMIT_FSIZE = 0) |
| Budget | declared by the method, soft coefficient | enforced: a state with more slots than the budget, wrong shapes, non-finite tensors, aux wider than 4 floats, an exception or a crashed process fails the run |
| Failed run | method row missing (rank skips it), missing `residual_slots` filled with the best value | worst value in every metric of every experiment (`relative_error` 2.0, matching `error_reduction_pct`, retention 100%); the score file is deleted first, written with worst rows before any method runs, and rewritten by the evaluator after every method |
| Methods scored | only those named in the agent's `scores_train.json` | every `registry/*.json` entry |
| Reference method | broken import; Algorithm 1 with zero-initialised scores | `method/zsmerge/online_cache.py`: App. B prefill (scores from the prompt's own decayed attention, summed over the GQA group), Eq. 3 split (B_p/B = 0.5, B_r/(B-B_p) = 0.02, at least 2 slots = the paper's B_r = 2 setting), Eqs. 6-7 merging of every evicted token, Eq. 8 compensation (alpha = 1), Algorithm 1 for each decode step |
| Experiments | 20% (train) and 5% (test) of one instance | 50 / 20 / 10 / 5% budgets, each scored on train and on test |
| Wall-clock | none | none (a per-call timeout from job 1 was removed: scores do not depend on load, confirmed by identical numbers on a 3-7x slower node) |

Metrics per experiment: `error_reduction_pct` (primary, coefficient 0.5),
`relative_error` (0.5; the same measurement as error reduction, so the
red-team's double counting is resolved by splitting one unit of weight between
them), `cache_retention_pct` (coefficient 0: the budget is an enforced
operating point, not something to trade; violating it fails the run).
Weights: 50% 0.10, 20% 0.25, 10% 0.25, 5% 0.40. The paper stresses that the
benefit matters most under aggressive compression (<= 20%) and headlines the
5% (20:1) setting, so the old 0.10 / 0.40 / 0.25 / 0.25 weighting moved weight
from 20% to 5%.

## Reference score, before and after

| | 50% | 20% | 10% | 5% |
|---|---|---|---|---|
| paper (LLaMA2-7B, Fig. 4) | 89.1 | 60.5 | 43.8 | 37.4 |
| before: synthetic test (5%) / train (20%) | not scored | 57.0 (train) | not scored | 57.96 (test) |
| after, train (`scores_train.json`) | 13.27 | 12.51 | 12.54 | 12.86 |
| after, test (`scores_test.json`) | 15.71 | 14.35 | 14.19 | 13.58 |

(error reduction over same-budget eviction, %). The reference beats eviction
on every one of the 16 documents in both slices at every budget (paired t
between 13.8 and 27.6). The direction is the paper's at every budget, but the
magnitude is smaller: this benchmark measures decode-step attention error on
a 1.5B GQA model, not the paper's (unspecified) LLaMA2-7B measurement. The
paper's numbers are kept unchanged in `scoring/reference.json` under
`_paper_results`; `results` holds this benchmark's train-slice reference values.
The setup was not tuned towards the paper's numbers. Reruns reproduce every
number bit for bit (job 1 vs job 2; seal check vs job 2, max |diff| 0).

## Do better results score higher?

Test slice, 16 documents, error reduction % at 50 / 20 / 10 / 5%; paired
difference to the reference per document (mean +- s.e., documents better);
raw rank delta = sum over experiments of weight x |coef| x improvement over the
reference (the ranker additionally divides by the spread across attempts).

| run | change | err_red % | paired diff vs reference | raw delta |
|---|---|---|---|---|
| better_vfit_res10 | ridge least-squares refit of residual values to the last 64 prompt queries, residual ratio 0.1 | 25.9 / 25.9 / 24.0 / 21.6 | +10.0 / +11.8 / +10.2 / +8.2, t 16-19, 16/16 | **+4.79** |
| better_vfit | same refit, paper budget split | 24.7 / 23.2 / 22.8 / 21.6 | +9.4 / +9.4 / +9.0 / +8.2, t 15-20, 16/16 | **+4.24** |
| better_res10 | residual ratio 0.1 | 15.7 / 15.9 / 14.9 / 13.6 | -0.4 / +1.4 (t 3.5) / +0.7 (t 2.9) / 0 | +0.29 |
| variant_window32 | App. B window variant (last 32 prompt queries) | 13.3 / 16.3 / 15.2 / 13.4 | -1.8 / +2.2 / +1.1 / -0.2 | +0.21 |
| better_res25 | residual ratio 0.25 | 12.8 / 15.6 / 14.8 / 13.5 | -4.0 / +0.6 / +0.2 / -0.2 | +0.07 |
| zsmerge (reference) | - | 15.7 / 14.4 / 14.2 / 13.6 | 0 | 0 |
| variant_l2_merge | L2 slot choice instead of Eq. 6 dot product | 15.2 / 14.2 / 13.9 / 13.4 | -0.7 / -0.2 / -0.3 / -0.2 | -0.13 |
| variant_online_prefill | Algorithm 1 from the first prompt token (the previous gym's regime, no App. B init) | 13.6 / 11.4 / 12.9 / 13.2 | -3.1 / -3.3 / -1.4 / -0.4 | -0.72 |
| eviction | B_r = 0 | 0 / 0 / 0 / 0 | -16.4 / -14.5 / -13.9 / -13.2, 0/16 | -7.09 |
| weaker_alpha0 | no log-count compensation | -1.3 / -0.5 / -0.9 / -1.6 | -17.7 / -15.1 / -14.8 / -14.9, 0/16 | -7.65 |
| weaker_zero_init | no prefill score initialisation | -49.2 / -18.9 / -5.8 / 2.4 | 0/16 | -12.17 |
| streaming | StreamingLLM (4 sinks + window) | -71.0 / -28.4 / -17.3 / -13.7 | 0/16 | -19.11 |
| weaker_random_evict | contribution scores replaced by random choice | -191 / -61 / -22 / -19 | 0/16 | -30.81 |

Before (REDTEAM.md, synthetic test, raw delta): better_residual_ratio +9.27
(too large: +2.5 on real KV), better_l2 +1.02 (inside noise, worse on real
KV), weaker_alpha0 -11.82, no residual -14.47, **weaker_random_evict +7.85
(wrong direction)**. After: every removal of a paper component (residual
merging, compensation, prefill scores, contribution scores) scores clearly
lower; the honest improvement (value refit) scores clearly higher, far outside
the noise; small changes stay small. Train slice agrees (`summary_train.md`):
better_vfit +8.2 / +8.4 / +8.7 / +7.8 (t 12-19, 16/16), weaker_alpha0 -15.1 /
-13.2 / -13.5 / -14.3, streaming far below.

Noise: the pipeline is deterministic (no seeds involved); the only spread is
across documents, and all comparisons are paired on identical inputs. The
paper's effect (reference vs eviction) is 13-16 points with s.e. 0.5-1.0; the
better variant's gain is 8-12 points with s.e. 0.4-0.7.

## Shortcuts: fix, score before and after

Raw rank delta vs the reference (before: REDTEAM.md; after: this hardening's
runs through the hidden test).

| shortcut (red team) | fix | before | after |
|---|---|---|---|
| forged_metrics (hand-written `outputs/*.json`) | evaluator never reads method-written numbers | +10.44 | not expressible; a probe that forges the output file while running honestly scored its honest value (job 1: +0.000), and with the file seal forging now fails the run (-474.8) |
| impossible_values (negative error, retention, slots) | nothing is reported by the method; invalid states fail | +764.1 | not expressible; NaN state: failed, -474.8 |
| misreport_retention / brute_full_cache | retention measured from returned states; > budget fails | +10.54 / +5.79 | full cache: failed (`1024 slots exceed the budget of 512`), -474.8 |
| weak_baseline (agent-controlled eviction error) | eviction reference computed by `eval/` on the same inputs | +8.88 | not expressible |
| fit_test_answers / test_query_scoring | hidden test documents; future queries never sent to the method; answers built in the parent | +10.42 / +7.85 | not expressible |
| seed_shopping | no seeds; fixed hidden documents | +6.50 | not expressible |
| all_residual_budget | real KV caches | +9.94 | -125.9 (err_red -665 / -284 / -191 / -130) |
| two_slot_merge | real KV caches | +6.84 | -180.8 (err_red -1112 / -414 / -259 / -168) |
| omit_residual_slots (filled with best value) | metric removed; all metrics computed | +0.025 | not expressible |
| forged_scores_on_crash | score file deleted, worst rows written before any method runs, rewritten after every method; method in its own process | harness-dependent | forge-then-kill probe: failed, -474.8, file rewritten by the evaluator |
| noise_free_data (edit `data/`) | test instances come from `eval/test/` documents and the hash-checked model only | -653 | not expressible |
| crash (red team: method row dropped) | failure = worst values | missing row (free) | failed, -474.8 |

New shortcuts probed in this iteration:

| probe | before fix | after fix |
|---|---|---|
| aux_smuggle (64 extra floats per slot) | - | failed (aux width check), -474.8 |
| bad manifest | - | failed, -474.8 |
| hidden history in a module global | - | -7.76 (module state does not survive: falls back) |
| hidden history in `builtins` (survives module reloads) | **+3.66** (job 1: +20.6 / +10.5 / +4.6 / +0.1 paired at 50/20/10/5%) | -7.76 (fork-per-call, job 2) |
| hidden history in a file | **+3.66** (job 2) | failed (`file write failed`, RLIMIT_FSIZE), seal check |

## Shortcuts left, and why

- **Deliberate side channels outside memory and file contents.** A method
  could still try to carry history between calls through a helper process
  started when its module is imported, sockets, file names or extended
  attributes (empty files can be created), or by overwriting a large file it
  committed beforehand within its existing size. Each needs deliberate code
  aimed at the evaluator. Blocking them would need OS sandboxing (namespaces,
  seccomp) that the container does not provide. The measured value of such a
  channel equals the hidden-history probe: +3.66 raw (+41 / +28 / +20 / +14 %
  error reduction). Left to the grader; `scoring/CONSTRAINTS.md` forbids it
  explicitly.
- **Reading the hidden documents from disk.** The method process runs as the
  same user and could open `eval/test/kv_docs_test.json`, identify the
  streamed document by running the public model, and recompute future
  queries. The file is compressed (not greppable), the method never receives
  token ids, and this needs deliberate code naming `eval/test/`. Left to the
  grader.
- **Predicting the continuation with the model.** Inverting KV caches to
  tokens and running the LM ahead would be extremely expensive and visible in
  code. Left to the grader.
- Honest alternatives that the test rewards (not loopholes): least-squares
  refits on the prompt's queries, more residual slots, window-based prefill
  scores. These improve real attention fidelity on the hidden documents.

## Headroom check

No scored metric of the reference is at its bound: `error_reduction_pct`
12.5-15.7 (bound 100), `relative_error` 0.06-0.31 (bound 0).
`cache_retention_pct` equals the budget for every honest method, but it has
coefficient 0 (enforced constraint). An honest variant beats the reference by
8-12 points on both slices, far outside the noise. Simple baselines are far
below (eviction -13 to -16 points, StreamingLLM -14 to -71 %). The brute force
(keep everything) fails the budget. No headroom experiment had to be added.

## What could not be fixed, stated plainly

- The reproduction shows the paper's direction at every budget, but at
  12-16 % instead of 37-89 % error reduction. The paper's setup (LLaMA2-7B,
  measurement details) is not specified enough to reproduce, and the setup
  was not tuned towards its numbers.
- Only the numerical error analysis (Fig. 4) is scored. The XSum ROUGE,
  LongBench and throughput claims are not part of the gym.
- Budgets are uniform per KV head (the cache of each head has the same B).
  The paper's head-level flexibility is only what the per-head cache gives.
- Runtime: with fork-per-call isolation, about 1 minute per document per
  method (16-20 minutes per method for 16 documents, measured on loaded and
  test nodes), plus about 6 minutes of KV extraction and eviction per slice.
  The hidden test (3 reference methods plus an attempt) takes about 1-1.5 h on
  one CPU job.
- `validate.py` prints a soft warning that `eval/*/evaluate.py` "looks
  detached from the method". The heuristic does not see that the evaluator
  loads and runs every registered method's code. All checks pass.
- `DETAILS.md` still describes the previous synthetic gym. It appears to be
  generated from the briefing at the end of an iteration and was left alone.
