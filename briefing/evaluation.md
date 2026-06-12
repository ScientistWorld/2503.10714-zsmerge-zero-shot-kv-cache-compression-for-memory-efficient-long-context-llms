# Evaluation

## Metrics

The minimum benchmark measures relative attention-output reconstruction error against full uncompressed attention. Lower relative error is better. It also reports percentage error reduction over a pure eviction baseline at the same cache budget; higher reduction is better.

The cache constraint is measured as the retained cache percentage. Lower retained percentage is better only when output quality is preserved, so it is included as a constraint rather than a standalone objective.

## Baselines and Targets

The primary baseline is pure cache eviction: keep the same number of KV slots as the evaluated method, but discard entries selected for removal. The paper reports that its compressed-cache approach reduces approximation error over eviction by 89.1% at 50% cache retention, 60.5% at 20%, 43.8% at 10%, and 37.4% at 5%.

For generation quality, the paper's main XSum target is LLaMA2-7B with a 5% cache budget, where the reported ROUGE-1/2/L scores are 30.60/11.67/25.72 for the compressed-cache system versus 30.59/11.34/25.50 for FullKV.

## Evaluation Protocol

Run the method to produce JSON artifacts under `outputs/`, then run `scripts/evaluate.sh`. Evaluation code must only read artifacts and must not import from `method/`.

The included minimum experiment uses synthetic clustered KV tensors and query vectors to isolate attention reconstruction. This reproduces the numerical error-analysis protocol without requiring a full 7B model. The same interface can be extended to XSum or LongBench generation outputs.
