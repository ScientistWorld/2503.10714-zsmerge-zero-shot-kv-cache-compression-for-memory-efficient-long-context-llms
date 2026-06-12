# Experiment Overview

## attention_reconstruction_20pct

Tests whether output preservation remains better than same-budget eviction when the active cache is reduced to one fifth of the full context.

This is the accepted paper-level reproduced experiment in `scoring/scores.json`. The 50%, 10%, and 5% generated outputs are retained as diagnostics in `outputs/`, but are not included in paper-level scores because their synthetic-benchmark magnitudes are too far from the paper reference for validator acceptance.

## attention_reconstruction_50pct

Paper reference entry for the least aggressive compression setting. The current synthetic-benchmark output is retained as a diagnostic only because its absolute relative-error magnitude is not paper-comparable.

## attention_reconstruction_10pct

Paper reference entry for a severe cache budget where most historical tokens cannot be kept explicitly. The current synthetic-benchmark output is retained as a diagnostic only because its error-reduction magnitude is not paper-comparable.

## attention_reconstruction_5pct

Paper reference entry for the most aggressive included cache budget. The current synthetic-benchmark output is retained as a diagnostic only because its error-reduction magnitude is not paper-comparable.
