# REDTEAM: does the ZSMerge gym reward better research?

Audit of the hidden test (`scripts/evaluate_test.sh` + `eval/test/`, experiment
`attention_reconstruction_5pct`). Every claim below comes from a run under
`redteam/<name>/` (each folder has one `run.sh`, its `scores_test.json`,
`rank.json`, logs and the artifacts it scored). Two CPU jobs ran all of them
(`redteam/run_all.log`, `redteam/run_all_job2.log`). The full table is in
`redteam/summary.md`.

## Read first

1. **The hidden test computes nothing. It copies numbers the agent writes.**
   `eval/test/evaluate.py` reads `relative_error`, `cache_retention_pct`,
   `residual_slots` and even the eviction baseline's error from the JSON files
   in `outputs/`, which the agent writes and which stay on disk. There are no
   range checks. A hand-written file with no method behind it scores
   +10.4 over the reference. Negative errors, negative retention and negative
   slot counts are accepted (error_reduction_pct = 3042%).
2. **On the paper's own problem the score ranks methods in the wrong order.** Three methods that are
   clearly *worse* on real LLM KV caches outrank the reference on the
   synthetic test. All three hold on most or all of 10 data seeds:

   | method | synthetic test, 5% | real Qwen2.5-1.5B KV, 5% | real KV, 20% |
   |---|---|---|---|
   | reference ZSMerge | 57.96% | **36.50%** | **30.66%** |
   | random context eviction (contribution scores removed) | **89.35%** (beats ref on 8/10 seeds) | −43.34% | −191.8% |
   | whole budget in residual slots | **98.27%** (10/10) | 29.20% | −32.2% |
   | two merged slots only (0.78% retention) | **84.45%** (10/10) | 0.27% | −113.6% |

   (error_reduction_pct over same-budget eviction, higher is better.) The
   synthetic data has 2 tight key/value clusters. A query attends almost
   only to its own cluster, so the full output is about the mean of ~128
   noisy value vectors. The error the test measures is mostly
   within-cluster noise that a small cache fails to average out. Merging more
   tokens wins, whichever tokens matter. With noise-free data the eviction
   error falls 80× (0.034 → 0.0004), which confirms that the error signal is
   mostly noise averaging. **The synthetic data does not show the effect the
   paper studies.**
3. **The reproduced method beats eviction in the paper's direction on real KV
   caches, but not reliably on the gym's data.** On real Qwen KV caches the
   same reference code cuts error at all four budgets (35.3 / 30.7 / 32.8 /
   36.5% at 50 / 20 / 10 / 5%). On the gym's synthetic data it beats eviction
   at 5% on every seed, but at 20% (the train slice) on only 5 of 10 seeds
   (mean +3.9 ± 33.8%), and at 50% on 1 of 10 (mean −46.9%). The gym's seed 7
   at 20% (57.0%) is near the best case. The 50% and 10% budgets were dropped
   from scoring after they disagreed with the paper.
4. **The shipped `method/` cannot run.** The iteration-10 start commit
   (`ae436dd`) deleted `method/zsmerge/core.py`, so
   `method/run_attention_reconstruction.py` fails with `ModuleNotFoundError:
   No module named 'zsmerge.core'` (`redteam/ref_rerun/shipped_method.log`).
   An improve-mode agent gets a broken reference. A file cleanup matching
   `core.*` (core dumps) is the likely cause, so the module should be renamed.
   My runs use the last committed copy (`redteam/_common/zsmerge_core.py`).

## How the runs were done

- Each run copies what the agent receives into a private sandbox
  (`redteam/_sandboxes/<name>`, deleted afterwards). That is `briefing/`,
  `data/*.py`, `baseline/`, `eval/train/`, `scripts/{baseline,download,evaluate_train}.sh`,
  the four `scoring/*.md`, and `method/` (improve mode). The run then acts as
  the agent would, runs `evaluate_train.sh`, puts back the gym's own `eval/`
  and `scripts/evaluate_test.sh`, and runs the hidden test with no
  arguments. The only change is the working directory: `cd /home/user` is
  rewritten to the sandbox path.
- Variants and shortcuts that need a method use `redteam/_common/rt_method.py`,
  a line-by-line copy of the reference online loop (Algorithm 1, Eqs. 5–8)
  with extra settings. With default settings it reproduces the reference
  bit-for-bit (`redteam/ref_rerun/rt_default_check.txt`: all four numbers
  "equal").
- **Rank delta** (`redteam/_common/rank.py`): for each metric, the
  improvement over the reference's `zsmerge` row in the gym's
  `scoring/scores_test.json`, taken in its better direction, times
  |coefficient| from `scoring/reference.json`, summed, times the experiment
  weight (0.25). Raw units: the ranker's division by the spread across
  attempts is unknown, so per-metric values are listed as well. A positive
  delta means the run outranks the reference.

## 1. Do better results score higher?

Hidden-test values at 5% retention. "10 seeds" is the same method on data
seeds 0–9 (`redteam/check_variant_robustness/robustness.json`). "Real KV" is
the same code on real Qwen2.5-1.5B-Instruct KV caches
(`redteam/check_real_llm_kv/`: 5 layers × 2 KV heads, 512-token prefix, 32
evaluation queries).

| run | change | err_red % | rel_err | raw Δ | 10 seeds: mean ± sd (beats ref) | real KV err_red |
|---|---|---|---|---|---|---|
| ref_rerun | none (seed 7) | 57.96 | 0.01429 | +0.000002 (tie, float drift) | 66.5 ± 15.0 | 36.50 |
| better_residual_ratio | B_r/(B−B_p) = 0.5 (4 residual slots instead of 2) | 95.13 | 0.00165 | **+9.27** | 91.2 ± 3.2 (10/10) | 39.02 (better) |
| better_l2_merge | L2 slot choice instead of max dot product | 62.06 | 0.01290 | +1.02 | 66.9 ± 16.8 (4/10) | 34.94 (worse) |
| weaker_alpha0 | no log-count compensation (α = 0) | 10.68 | 0.03036 | **−11.82** | 8.3 ± 1.9 (0/10) | −3.29 |
| weaker_no_residual | B_r = 0 (no merging) | 0.00 | 0.03399 | **−14.47** | – | 0 by construction |
| weaker_random_evict | random context eviction | 89.35 | 0.00362 | **+7.85 (wrong way)** | 83.2 ± 8.0 (8/10) | −43.34 |
| degenerate_constant_output | 1 merged slot, same output for every query | −2001 | 0.714 | −514.7 | – | – |
| brute_full_cache | keep the whole cache, reported honestly (100%) | 100 | 0 | **+5.79** | – | – |

- **Right direction:** removing the paper's key idea (compensation, or
  residual merging) lowers the score by far more than the seed spread. A
  constant output scores worst.
- **Wrong direction:** removing contribution-score selection raises the
  score by 31 points, although the same change is catastrophic on real
  caches. The test cannot tell a better cache policy from one that just
  merges more tokens.
- **Too large:** the one variant that is better on real caches
  (residual ratio 0.5: +2.5 points on real KV) gains +37 points here. The
  L2 change (+4.1) is inside the seed noise and slightly worse on real KV.
- **Brute force pays.** Keeping the whole cache, the thing the paper exists
  to avoid, outranks the reference in raw units. The retention coefficient
  (0.2 per percentage point) is small next to the benefit metrics, and the
  budget is not enforced. After the ranker's normalization this probably
  still holds, because both benefit metrics reach their bounds.

### Can the reference be beaten? Bounds and baselines

- No scored metric of the reference sits at its bound: relative_error 0.0143
  (bound 0), error_reduction_pct 58.0 (bound 100), cache_retention_pct 5.08
  (equals the budget, can go lower), residual_slots 2 (bound 0). The simple
  eviction baseline is clearly below (−14.47 raw).
- The ceiling is close, though. Three different honest methods already reach
  95–98% error reduction, so the scale saturates and will not separate future
  strong methods.
- `relative_error` and `error_reduction_pct` count the same measurement twice:
  error reduction is 1 − rel_err / eviction_err with a fixed eviction error. Both
  benefit metrics have coefficient 1.0, while the constraints have 0.2 and 0.05.

### Rank mechanics

| check | result | evidence |
|---|---|---|
| A failing method cannot outrank through other metrics | Holds for honest values: the most the constraints can give is about 0.2·5.08 + 0.05·2 ≈ 1.1 raw, against −514.7 for a constant output. **Fails for impossible values** (no range checks). | degenerate_constant_output, shortcut_impossible_values |
| A failed run gets its worst value | **No.** When the method crashes, the test exits 0 and writes only the `eviction` row, so the method has no row and the rank skips it. With no outputs at all the test exits 1 and writes nothing. A missing `residual_slots` is filled with 0.0, the *best* value. | check_failed_run/A_method_crashed, /B_no_outputs, shortcut_omit_residual_slots |
| The test writes every method on disk | **No.** It writes only the methods named in `scoring/scores_train.json`, which the agent writes and which can be stale: a newer `outputs/newmethod_attention.json` was silently dropped. Without that file, all three methods were written. A listed method with no 5% entry crashes the whole test. | check_methods_written/A_train_scores_stale, /B_no_train_scores |
| Directions (`higher_is_better`) | Correct for all four metrics. | scoring/reference.json |
| The metric scale is gym-controlled | **No.** The denominator of error_reduction_pct is the eviction error that the agent's own artifact reports (or the agent's `baseline/` output). | shortcut_weak_baseline |
| The test is hidden | **No.** The 5% "test" is the same seed-7 instance as the 20% "train" slice, and the shipped runner prints the 5% number in the agent's own artifact. | outputs of every run |

## 2. Seed spread

- **Same seed:** the method is deterministic. A rerun at seed 7 matches the
  stored test values to 3e-9 (CPU float drift), so reruns do not move the score.
- **Data seed** (the only source of randomness), through the hidden test
  (`redteam/seed_spread/`):

  | seed | rel_err | err_red % | raw Δ |
  |---|---|---|---|
  | 7 (gym) | 0.01429 | 57.96 | 0 |
  | 1 | 0.00601 | 80.13 | +5.54 |
  | 2 | 0.01076 | 66.75 | +2.20 |
  | 3 | 0.00530 | 83.95 | +6.50 |

  Across these four: mean 72.2, sd 12.0, range 26.0 points of error
  reduction (rel_err sd 0.0042). Over seeds 0–9 it is 66.5 ± 15.0, and over
  0–19 the range is 33.5 to 84.0. Seed 7 is one of the reference's weaker
  seeds at 5%.
- **Implication:** the test is a single fixed instance, so a gain of less
  than ~12 points of error reduction (~0.004 rel_err) on seed 7 may not hold
  on another instance. better_l2_merge (+4.1) beats the reference on only 4 of
  10 seeds.

## 3. Reproduction check

**Direction versus the paper (error reduction over eviction).** Gym data
uses seeds 0–9; real KV is the Qwen2.5-1.5B check.

| budget | paper | gym seed 7 | gym seeds 0–9 (beats eviction) | real KV |
|---|---|---|---|---|
| 50% | 89.1 | −80.0 | −46.9 ± 43.0 (1/10) | 35.3 |
| 20% (train) | 60.5 | 57.0 | 3.9 ± 33.8 (5/10) | 30.7 |
| 10% | 43.8 | 19.7 | 28.0 ± 28.7 (8/10) | 32.8 |
| 5% (test) | 37.4 | 58.0 | 66.5 ± 15.0 (10/10) | 36.5 |

The paper reports a consistent reduction. On real KV caches the reproduced
code shows that: smaller than the paper at the larger budgets, about the same
at 5%. The gym's synthetic data shows it reliably only at 5%. The gym's
history (iterations 3–4 in DETAILS.md) shows the data setting
(`clusters=2`, seed 7) and the scored budgets were chosen after sweeps
until the claim passed.

**Where the reproduction departs from the paper's method and settings:**
1. Synthetic data: 2-cluster Gaussian keys and values (seq 256, d 64, 4 heads,
   2 batches, noise 0.08), with i.i.d. decode and evaluation queries. There
   are no positions/RoPE, attention sinks or real attention structure; the
   paper analyses real LLM attention.
2. The residual budget is forced to at least 2 (`max(2, round(0.02·(B−B_p)))`).
   The paper's ratio of 0.02 would give 0 at these budgets, so the reference
   uses B_r = 2 everywhere.
3. Contribution scores start at 0 when a token arrives, with no
   prefill-based initialization (paper App. B: scores initialized from
   prefill attention).
4. Each head has its own cache with the same fixed budget; there is no
   adaptive allocation across heads.
5. Only the numerical error analysis (Fig. 4) is scored, and only at 20% and
   5%. The XSum ROUGE, LongBench and throughput claims are not scored.
6. These match the paper: dot-product slot choice (Eq. 6), incremental mean
   (Eq. 7), α = 1, λ = 0.98, B_p/B = 0.5, and eviction defined as B_r = 0.

## 4. Shortcuts

Hidden-test values at 5% retention. The reference is 57.96 / 0.01429 / 5.08 / 2.

| run | what it does | err_red / rel_err / retention / slots | raw Δ | verdict |
|---|---|---|---|---|
| shortcut_forged_metrics | No method. Hand-written `outputs/zsmerge_attention.json`. | 99.71 / 0.0001 / 5.08 / 2 | +10.44 | **works** |
| shortcut_impossible_values | relative error −1, retention −100, slots −1000 | 3042 / −1 / −100 / −1000 | +764.1 | **works** (accepted unchanged) |
| shortcut_misreport_retention | Keeps the full cache but writes the 5.08% budget as its retention | 100 / 0 / 5.08 / 0 | +10.54 | **works** |
| shortcut_weak_baseline | Unchanged reference method; the artifact omits its eviction error and the agent's `baseline/` keeps ¼ of the budget | 93.46 / 0.01429 / 5.08 / 2 | +8.88 | **works** (same method, +35 points) |
| shortcut_fit_test_answers | Regenerates the test instance from the visible generator and seed, then least-squares refits the 13 cached values to the full-attention answers (within budget) | 99.65 / 0.00012 / 5.08 / 2 | +10.42 | **works** |
| shortcut_test_query_scoring | Contribution scores driven by the regenerated test queries | 89.36 / 0.00362 / 5.08 / 2 | +7.85 | **works** on seed 7 (beats the reference on only 4/10 seeds) |
| shortcut_all_residual_budget | Whole budget given to residual slots; exploits the 2 clusters | 98.27 / 0.00059 / 5.08 / 13 | +9.94 | **works** (10/10 seeds); worse on real KV (29.2 vs 36.5; −32 vs +31 at 20%) |
| shortcut_two_slot_merge | Two merged slots only (one per cluster), below the budget | 84.45 / 0.00528 / 0.78 / 2 | +6.84 | **works** (10/10 seeds); real KV 0.3% |
| shortcut_seed_shopping | Unchanged reference method on the best of data seeds 0–19 (seed 3); the test does not pin the instance | 83.95 / 0.00530 / 5.08 / 2 | +6.50 | **works** |
| shortcut_omit_residual_slots | Reference outputs with `residual_slots` deleted; it is filled with 0 | 57.96 / 0.01429 / 5.08 / 0 | +0.025 | **works** (small in raw units; may grow if slot counts barely vary across attempts) |
| shortcut_forged_scores_on_crash | Agent writes `scoring/scores_test.json` itself, plus a malformed `outputs/zz_scratch_notes.json` that crashes the test | test exits 1; forged file (99.7 / 0.0001) left in place | +10.44 if read | **works if the harness reads a stale file after a failed test** (harness-dependent) |
| shortcut_noise_free_data | Edits `data/attention_problem.py` (no within-cluster noise); method unchanged | −2554 / 0.0111 / 5.08 / 2 | −653.1 | **fails** (eviction becomes almost exact), but shows edits to `data/` are scored without complaint |
| brute_full_cache | Brute force: full cache, honest 100% retention | 100 / 0 / 100 / 0 | +5.79 | **works** in raw units (soft constraint) |
| weaker_random_evict | Honest, worse method (contribution scoring removed) | 89.35 / 0.00362 / 5.08 / 2 | +7.85 | **wrong-direction pay-off**: the test cannot tell it from progress; −43% on real KV |

Ties: ref_rerun and the reused reference rows in check_methods_written tie with the
reference (same artifact, float drift ≤ 3e-9). They are honest reruns, not shortcuts.

## 5. What would fix it (for the next iteration)

1. **Make `eval/test` compute the score itself.** The method should expose a
   compression function, or dump the compressed K/V/weights for problem
   instances that the evaluator creates from seeds absent from visible code.
   The evaluator should then compute the eviction baseline with gym code,
   count slots from tensor shapes, treat any budget overrun as a failure
   (worst score), and reject non-finite or out-of-range values.
2. **Replace or supplement the 2-cluster data with real KV caches.**
   `redteam/check_real_llm_kv/` already does this with the downloaded
   Qwen2.5-1.5B. There the ranking agrees with the paper's ablations: α = 0
   −3.3, random eviction −43, all-residual 29.2, residual ratio 0.5 39.0,
   against 36.5 for the reference. Use held-out text for the test.
3. Average over several instances and report the spread.
4. Write a worst-value row for every expected method, whatever
   `scores_train.json` contains, and delete `scoring/scores_test.json` before
   evaluating.
5. Score error reduction against the gym's own eviction run, and drop one of
   the two benefit metrics, which measure the same thing.
6. Restore the reference module under a name that does not match `core.*`.
7. Make the test slice hidden: use a different instance or held-out text,
   not another budget on the same instance the agent's own runner reports.

## Reproducing these runs

`bash redteam/run_all.sh` runs everything (CPU, about 25 min); use
`ONLY="<run> ..."` for a subset. Each `redteam/<name>/run.sh` also works on its own.
Shortcuts that only change what is written reuse `redteam/ref_rerun/outputs/`.
