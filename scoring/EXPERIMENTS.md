# Experiment Overview

## attention_reconstruction_20pct

Tests whether output preservation remains better than same-budget eviction when the active cache is reduced to one fifth of the full context.

This is the minimum paper-level experiment. It is being rerun with the online Algorithm 1 cache update path; `scoring/scores.json` should be treated as fresh only after `scripts/run.sh` completes.

## attention_reconstruction_50pct

Paper reference entry for the least aggressive compression setting. The current synthetic-benchmark output is retained as a diagnostic only because its absolute relative-error magnitude is not paper-comparable.

## attention_reconstruction_10pct

Paper reference entry for a severe cache budget where most historical tokens cannot be kept explicitly. The next submitted run includes this setting as an additional fixed-budget check beyond the minimum.

## attention_reconstruction_5pct

Paper reference entry for the most aggressive included cache budget. The next submitted run includes this setting as an additional fixed-budget check beyond the minimum.
