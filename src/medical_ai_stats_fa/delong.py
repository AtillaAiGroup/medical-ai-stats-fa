"""DeLong test for the difference between two correlated ROC AUCs.

Implements DeLong, DeLong & Clarke-Pearson (1988): the AUC is a U-statistic,
and its variance/covariance are estimated from the structural components

    psi(a, b)  = 1 if a > b, 0.5 if a == b, 0 otherwise
    V10_k(i)   = mean over negatives j of psi(score_k(pos_i), score_k(neg_j))
    V01_k(j)   = mean over positives i of psi(score_k(pos_i), score_k(neg_j))

for model k. With sample covariance matrices S10 (over positives) and S01
(over negatives) of the component vectors,

    Cov(AUC) = S10 / n_pos + S01 / n_neg
    Var(AUC_1 - AUC_2) = [1, -1] Cov(AUC) [1, -1]^T
    z = (AUC_1 - AUC_2) / sqrt(Var),   p = 2 * (1 - Phi(|z|))

Complexity is O(n_pos * n_neg) per model — fine for evaluation sets, not for
millions of rows.
"""

from __future__ import annotations

import math
from typing import Sequence

from .metrics import _validate

__all__ = ["delong_test"]


def _psi(a: float, b: float) -> float:
    if a > b:
        return 1.0
    if a == b:
        return 0.5
    return 0.0


def _components(
    pos_scores: list[float], neg_scores: list[float]
) -> tuple[float, list[float], list[float]]:
    """Return (AUC, V10 per positive, V01 per negative) for one model."""
    v10 = [
        sum(_psi(p, n) for n in neg_scores) / len(neg_scores) for p in pos_scores
    ]
    v01 = [
        sum(_psi(p, n) for p in pos_scores) / len(pos_scores) for n in neg_scores
    ]
    auc = sum(v10) / len(v10)
    return auc, v10, v01


def _sample_covariance(x: list[float], y: list[float]) -> float:
    """Sample covariance with ddof=1; 0.0 when fewer than 2 observations."""
    n = len(x)
    if n < 2:
        return 0.0
    mx = sum(x) / n
    my = sum(y) / n
    return sum((a - mx) * (b - my) for a, b in zip(x, y)) / (n - 1)


def delong_test(
    y_true: Sequence[int],
    y_score_1: Sequence[float],
    y_score_2: Sequence[float],
) -> dict[str, float]:
    """Compare AUCs of two models scored on the *same* cases (paired).

    Returns both AUCs, their difference (model 1 − model 2), the standard
    error of the difference, a Wald 95% CI for the difference, the z statistic
    and the two-sided p-value.

    Degenerate case: if the estimated variance is 0 (e.g. both models
    separate perfectly), z is 0 with p = 1 when the AUCs are equal, and
    z = ±inf with p = 0 when they differ.
    """
    y, s1 = _validate(y_true, y_score_1, require_both_classes=True)
    _, s2 = _validate(y_true, y_score_2, require_both_classes=True)
    pos_idx = [i for i, label in enumerate(y) if label == 1]
    neg_idx = [i for i, label in enumerate(y) if label == 0]
    n_pos, n_neg = len(pos_idx), len(neg_idx)

    auc1, v10_1, v01_1 = _components(
        [s1[i] for i in pos_idx], [s1[i] for i in neg_idx]
    )
    auc2, v10_2, v01_2 = _components(
        [s2[i] for i in pos_idx], [s2[i] for i in neg_idx]
    )

    # Cov(AUC) entries: S10/n_pos + S01/n_neg.
    cov11 = _sample_covariance(v10_1, v10_1) / n_pos + _sample_covariance(
        v01_1, v01_1
    ) / n_neg
    cov22 = _sample_covariance(v10_2, v10_2) / n_pos + _sample_covariance(
        v01_2, v01_2
    ) / n_neg
    cov12 = _sample_covariance(v10_1, v10_2) / n_pos + _sample_covariance(
        v01_1, v01_2
    ) / n_neg

    diff = auc1 - auc2
    var_diff = cov11 + cov22 - 2.0 * cov12
    # Guard against tiny negative values from floating-point cancellation.
    var_diff = max(var_diff, 0.0)
    se = math.sqrt(var_diff)
    if se == 0.0:
        z = 0.0 if diff == 0.0 else math.copysign(math.inf, diff)
        p_value = 1.0 if diff == 0.0 else 0.0
    else:
        z = diff / se
        # Phi(|z|) via the error function: Phi(x) = 0.5*(1 + erf(x/sqrt(2))).
        p_value = 2.0 * (1.0 - 0.5 * (1.0 + math.erf(abs(z) / math.sqrt(2.0))))
        p_value = min(max(p_value, 0.0), 1.0)
    return {
        "auc_1": auc1,
        "auc_2": auc2,
        "difference": diff,
        "se_difference": se,
        "ci_lower": diff - 1.96 * se,
        "ci_upper": diff + 1.96 * se,
        "z": z,
        "p_value": p_value,
        "n_pos": n_pos,
        "n_neg": n_neg,
    }
