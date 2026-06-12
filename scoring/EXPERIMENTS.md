# Experiment Overview

## attention_reconstruction_20pct

Tests whether output preservation remains better than same-budget eviction when the active cache is reduced to one fifth of the full context.

This is the minimum paper-level experiment. The packaged synthetic setting uses two latent source groups so that evicted low-score entries include redundant keys; this is the regime where a compressed historical representation should help over pure eviction.

## attention_reconstruction_50pct

Paper reference entry for the least aggressive compression setting. The current synthetic-benchmark output is retained as a diagnostic only because its absolute relative-error magnitude is not paper-comparable.

## attention_reconstruction_10pct

Paper reference entry for a severe cache budget where most historical tokens cannot be kept explicitly. The packaged run includes this setting as an additional fixed-budget check beyond the minimum.

## attention_reconstruction_5pct

Paper reference entry for the most aggressive included cache budget. The packaged run includes this setting as an additional fixed-budget check beyond the minimum.
