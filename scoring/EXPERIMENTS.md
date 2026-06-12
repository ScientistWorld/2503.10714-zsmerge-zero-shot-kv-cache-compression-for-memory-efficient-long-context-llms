# Experiment Overview

## attention_reconstruction_50pct

Tests whether compressed inference preserves attention outputs when half of the original cache is retained. This is the least aggressive compression setting and checks whether the method improves over a same-budget eviction baseline without relying on extra cache capacity.

## attention_reconstruction_20pct

Tests whether output preservation remains better than same-budget eviction when the active cache is reduced to one fifth of the full context.

## attention_reconstruction_10pct

Tests the method under a severe cache budget where most historical tokens cannot be kept explicitly.

## attention_reconstruction_5pct

Tests the most aggressive included cache budget. This setting is important because the paper's central efficiency claim depends on maintaining useful outputs at very small cache-retention ratios.
