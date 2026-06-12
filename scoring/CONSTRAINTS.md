# Scientist Constraints

## Model And Computation

For the included attention-reconstruction benchmark, scientists must use the provided tensor-generation configuration or an explicitly documented smaller setting for smoke tests. Increasing sequence length, hidden dimension, number of heads, batch count, or evaluation-query count is not allowed for reported scores unless the reference benchmark is updated for everyone.

## Data

The synthetic KV tensors are generated from the fixed code and seed in `method/run_attention_reconstruction.py`. Do not replace the generator with an easier distribution for reported scores. Additional generation-quality experiments may use the downloaded model and public datasets, but must be reported as separate experiments.

## Cache Budget

Reported improvements must use the same cache-retention percentages as the benchmark: 50%, 20%, 10%, and 5%. A method may rearrange how the budget is allocated internally, but it may not keep more KV slots than the stated budget for that experiment.

## Evaluation

All reported scores must be produced by `scripts/evaluate.sh`, which reads output artifacts and does not import from `method/`. Do not edit evaluation code to call a specific solution implementation.

## Compliance Checklist

- [ ] Reported scores use the fixed benchmark seed and tensor sizes
- [ ] Cache retention percentages are unchanged
- [ ] No method keeps more active KV slots than the experiment budget
- [ ] `eval/` does not import from `method/`
- [ ] `scripts/evaluate.sh` writes `scoring/scores.json`
