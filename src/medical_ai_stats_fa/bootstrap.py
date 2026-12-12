"""Seeded percentile bootstrap confidence intervals (standard library only)."""

from __future__ import annotations

import random
from typing import Optional, Sequence

from .metrics import roc_auc, threshold_metrics

__all__ = ["bootstrap_metrics", "percentile"]


def percentile(sorted_values: Sequence[float], q: float) -> float:
    """``q``-quantile (q in [0, 1]) by linear interpolation (type 7).

    ``sorted_values`` must already be sorted ascending and non-empty. This is
    the same definition as NumPy's default ``linear`` method.
    """
    if not sorted_values:
        raise ValueError("percentile of an empty sequence")
    if not 0.0 <= q <= 1.0:
        raise ValueError(f"q must be in [0, 1], got {q}")
    if len(sorted_values) == 1:
        return float(sorted_values[0])
    pos = q * (len(sorted_values) - 1)
    lo = int(pos)
    hi = min(lo + 1, len(sorted_values) - 1)
    frac = pos - lo
    return sorted_values[lo] * (1.0 - frac) + sorted_values[hi] * frac


def bootstrap_metrics(
    y_true: Sequence[int],
    y_score: Sequence[float],
    threshold: float = 0.5,
    n_bootstrap: int = 1000,
    seed: int = 42,
    alpha: float = 0.05,
) -> dict[str, dict[str, Optional[float]]]:
    """Percentile bootstrap CIs for ROC AUC, sensitivity and specificity.

    Procedure: draw ``n_bootstrap`` resamples of the cases with replacement
    (same size N, indices from ``random.Random(seed)`` so results are exactly
    reproducible for a given seed), recompute each metric on every resample,
    and report the ``alpha/2`` and ``1 - alpha/2`` percentiles of the
    bootstrap distribution as the ``100*(1-alpha)%`` interval.

    A resample that happens to contain a single class cannot yield an AUC
    (and may not yield sensitivity or specificity); such resamples are
    skipped *for that metric* and counted in ``n_valid`` vs ``n_bootstrap``.
    The same resampled indices are used for all three metrics within one
    replicate.
    """
    y = list(y_true)
    s = [float(v) for v in y_score]
    if len(y) != len(s) or not y:
        raise ValueError("y_true and y_score must be non-empty and equal length")
    if n_bootstrap < 1:
        raise ValueError("n_bootstrap must be >= 1")
    if not 0.0 < alpha < 1.0:
        raise ValueError("alpha must be in (0, 1)")

    rng = random.Random(seed)
    n = len(y)
    draws: dict[str, list[float]] = {
        "roc_auc": [],
        "sensitivity": [],
        "specificity": [],
    }
    for _ in range(n_bootstrap):
        idx = [rng.randrange(n) for _ in range(n)]
        by = [y[i] for i in idx]
        bs = [s[i] for i in idx]
        if 0 < sum(by) < n:
            draws["roc_auc"].append(roc_auc(by, bs))
        m = threshold_metrics(by, bs, threshold)
        if m["sensitivity"] is not None:
            draws["sensitivity"].append(m["sensitivity"])
        if m["specificity"] is not None:
            draws["specificity"].append(m["specificity"])

    point = threshold_metrics(y, s, threshold)
    estimates: dict[str, Optional[float]] = {
        "roc_auc": roc_auc(y, s) if 0 < sum(y) < n else None,
        "sensitivity": point["sensitivity"],
        "specificity": point["specificity"],
    }
    result: dict[str, dict[str, Optional[float]]] = {}
    for name, values in draws.items():
        values.sort()
        result[name] = {
            "estimate": estimates[name],
            "ci_lower": percentile(values, alpha / 2.0) if values else None,
            "ci_upper": percentile(values, 1.0 - alpha / 2.0) if values else None,
            "n_bootstrap": n_bootstrap,
            "n_valid": len(values),
            "seed": seed,
        }
    return result
