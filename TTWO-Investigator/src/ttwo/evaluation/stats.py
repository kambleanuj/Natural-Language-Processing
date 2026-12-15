"""Uncertainty for small evaluation sets: bootstrap confidence intervals and paired comparison.

With only 50 test queries, one query is 2 percentage points. A mean without an interval
invites over-reading ("hybrid beats BM25 by 3 points!"), so every reported mean gets one.

Percentile bootstrap (Efron & Tibshirani 1993): resample the per-query scores WITH replacement
B times, compute the mean each time, and take the 2.5th and 97.5th percentiles as the 95%
interval. Paired comparison: resample QUERY INDICES once and apply them to both systems, so
the difference A - B is computed on the same queries (queries differ much more in difficulty
than systems do; pairing removes that noise). p = share of resamples where the difference
has the opposite sign (two-sided, doubled), a simple bootstrap test.
"""
from __future__ import annotations

import numpy as np

B_DEFAULT = 10_000
SEED_DEFAULT = 0


def bootstrap_ci(values: list[float], b: int = B_DEFAULT, seed: int = SEED_DEFAULT, alpha: float = 0.05) -> dict:
    x = np.asarray(values, dtype=float)
    if len(x) == 0:
        return {"mean": None, "lo": None, "hi": None, "n": 0}
    rng = np.random.default_rng(seed)
    idx = rng.integers(0, len(x), size=(b, len(x)))
    means = x[idx].mean(axis=1)
    return {"mean": round(float(x.mean()), 4), "lo": round(float(np.quantile(means, alpha / 2)), 4),
            "hi": round(float(np.quantile(means, 1 - alpha / 2)), 4), "n": int(len(x))}


def paired_bootstrap(a: list[float], b_vals: list[float], b: int = B_DEFAULT, seed: int = SEED_DEFAULT) -> dict:
    x, y = np.asarray(a, dtype=float), np.asarray(b_vals, dtype=float)
    assert len(x) == len(y), "paired comparison needs the same queries"
    d = x - y
    rng = np.random.default_rng(seed)
    idx = rng.integers(0, len(d), size=(b, len(d)))
    dm = d[idx].mean(axis=1)
    obs = float(d.mean())
    p = 2 * min(float(np.mean(dm <= 0)), float(np.mean(dm >= 0))) if obs != 0 else 1.0
    return {"diff": round(obs, 4), "lo": round(float(np.quantile(dm, 0.025)), 4),
            "hi": round(float(np.quantile(dm, 0.975)), 4), "p_bootstrap": round(min(1.0, p), 4),
            "wins": int((d > 0).sum()), "losses": int((d < 0).sum()), "ties": int((d == 0).sum())}
