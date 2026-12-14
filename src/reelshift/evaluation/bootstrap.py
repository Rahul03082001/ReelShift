"""Paired bootstrap over viewers (one decision per viewer, so decisions = viewers)."""

from __future__ import annotations

import numpy as np


def paired_bootstrap(base: np.ndarray, other: np.ndarray, n_resamples: int, seed: int) -> dict:
    base, other = np.asarray(base, float), np.asarray(other, float)
    if base.shape != other.shape or base.size == 0:
        raise ValueError("paired bootstrap needs equal-length, non-empty arrays")
    diff = other - base
    rng = np.random.default_rng(seed)
    idx = rng.integers(0, diff.size, size=(n_resamples, diff.size))
    boot = diff[idx].mean(axis=1)
    lo, hi = np.percentile(boot, [2.5, 97.5])
    mb = float(base.mean())
    return {
        "n": int(diff.size),
        "baseline_mean": round(mb, 6),
        "other_mean": round(float(other.mean()), 6),
        "abs_diff": round(float(diff.mean()), 6),
        "ci95": [round(float(lo), 6), round(float(hi), 6)],
        "relative_lift": round(float(diff.mean()) / mb, 6) if mb > 0 else None,
        "resamples": n_resamples,
        "seed": seed,
    }
