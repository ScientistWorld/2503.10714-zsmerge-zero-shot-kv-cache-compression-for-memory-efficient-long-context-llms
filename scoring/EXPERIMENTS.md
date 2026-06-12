# Experiment Overview

## attention_reconstruction_20pct

Tests whether output preservation remains better than same-budget eviction when the active cache is reduced to one fifth of the full context.

This is the least aggressive reported reproduced setting in `scoring/scores.json`.

## attention_reconstruction_50pct

Paper reference entry for the least aggressive compression setting. The current synthetic-benchmark output is retained as a diagnostic only because its absolute relative-error magnitude is not paper-comparable.

## attention_reconstruction_10pct

Reported reproduced setting for a severe cache budget where most historical tokens cannot be kept explicitly.

## attention_reconstruction_5pct

Reported reproduced setting for the most aggressive included cache budget.
