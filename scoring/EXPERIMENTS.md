# Experiment Overview

## attention_reconstruction_20pct

Tests whether output preservation remains better than same-budget eviction when the active cache is reduced to one fifth of the full context.

This is the minimum paper-level experiment. The packaged synthetic setting contains repeated latent structure so the benchmark tests whether a fixed-size cache can preserve information that is not captured by recency alone.

## attention_reconstruction_10pct

Tests a severe cache budget where most historical tokens cannot be kept explicitly. This setting is an additional fixed-budget check beyond the minimum.

## attention_reconstruction_5pct

Tests the most aggressive included cache budget. This setting checks whether the reconstruction benefit remains visible under very tight memory constraints.
