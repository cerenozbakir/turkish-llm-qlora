"""Uncertainty for accuracy numbers.

Benchmarks of 500-900 items have confidence intervals of several points, so a
"+1.5" after fine-tuning can easily be noise. Because base and fine-tuned models
answer the *same* items, a paired bootstrap gives much tighter intervals for the
difference than comparing two independent CIs.
"""

from __future__ import annotations

import numpy as np


def bootstrap_ci(
    correct: list[bool], n_boot: int = 10000, alpha: float = 0.05, seed: int = 0
) -> tuple[float, float, float]:
    x = np.asarray(correct, dtype=float)
    if x.size == 0:
        raise ValueError("no items")
    rng = np.random.default_rng(seed)
    means = x[rng.integers(0, x.size, size=(n_boot, x.size))].mean(axis=1)
    lo, hi = np.quantile(means, [alpha / 2, 1 - alpha / 2])
    return float(x.mean()), float(lo), float(hi)


def paired_bootstrap(
    base: list[bool], tuned: list[bool], n_boot: int = 10000, alpha: float = 0.05, seed: int = 0
) -> dict[str, float]:
    """Difference tuned - base with a CI and a two-sided bootstrap p-value."""
    a = np.asarray(base, dtype=float)
    b = np.asarray(tuned, dtype=float)
    if a.shape != b.shape or a.size == 0:
        raise ValueError("base and tuned must be non-empty and the same length")
    diff = b - a
    rng = np.random.default_rng(seed)
    boots = diff[rng.integers(0, diff.size, size=(n_boot, diff.size))].mean(axis=1)
    lo, hi = np.quantile(boots, [alpha / 2, 1 - alpha / 2])
    # share of bootstrap means on the other side of zero, doubled
    p = 2 * min((boots <= 0).mean(), (boots >= 0).mean())
    return {"delta": float(diff.mean()), "lo": float(lo), "hi": float(hi), "p": float(min(1.0, p))}
