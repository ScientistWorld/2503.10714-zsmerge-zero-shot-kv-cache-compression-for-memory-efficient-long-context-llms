"""Upstream-style HuggingFace attention patch for ZSMerge."""

from .mergekv import AttentionForward

__all__ = ["AttentionForward"]
