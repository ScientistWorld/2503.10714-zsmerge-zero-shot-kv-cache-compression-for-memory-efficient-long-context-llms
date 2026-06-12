# Scientist Constraints

## Model And Computation

For the included attention-reconstruction benchmark, scientists must use the provided tensor-generation configuration or an explicitly documented smaller setting for smoke tests. Increasing sequence length, hidden dimension, number of heads, batch count, or evaluation-query count is not allowed for reported scores unless the reference benchmark is updated for everyone.

## Data

The synthetic KV tensors are generated from the fixed code and seed in `data/attention_problem.py`. Do not replace the generator with an easier distribution for reported scores. Additional generation-quality experiments may use the downloaded model and public datasets, but must be reported as separate experiments.

## Cache Budget

Reported improvements must use the same cache-retention percentages as the scored benchmark in `scoring/scores.json`: 20% and 5%. A method may rearrange how the budget is allocated internally, but it may not keep more KV slots than the stated budget for that experiment. The 50% and 10% settings remain in `scoring/reference.json` as paper context and may be added back only after a method produces paper-consistent scores for them.

## Evaluation

All reported scores must be produced by `scripts/evaluate.sh`, which reads output artifacts and does not import from `method/`. Do not edit evaluation code to call a specific solution implementation.

## Compliance Checklist

- [ ] Reported scores use the fixed benchmark seed and tensor sizes
- [ ] Cache retention percentages are unchanged
- [ ] No method keeps more active KV slots than the experiment budget
- [ ] `eval/` does not import from `method/`
- [ ] `scripts/evaluate.sh` writes `scoring/scores.json`
