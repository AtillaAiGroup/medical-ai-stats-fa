"""Core evaluation metrics for binary medical tabular models.

Pure standard library. All formulas are documented in the docstrings so the
implementation can be audited line by line — the point of this sample.

Conventions
-----------
* ``y_true`` is a sequence of 0/1 labels (1 = positive class).
* ``y_score`` is a sequence of predicted probabilities in ``[0, 1]`` for
  calibration / Brier / decision-curve metrics. Rank-based metrics (ROC AUC,
  average precision) only require finite scores.
* A case is predicted positive at threshold ``t`` iff ``y_score >= t``.
"""

from __future__ import annotations

import math
from typing import Optional, Sequence

__all__ = [
    "roc_auc",
    "average_precision",
    "confusion_at_threshold",
    "threshold_metrics",
    "youden_threshold",
    "brier_score",
    "calibration_bins",
    "expected_calibration_error",
    "decision_curve",
    "subgroup_metrics",
]


def _validate(
    y_true: Sequence[int],
    y_score: Sequence[float],
    *,
    require_probability: bool = False,
    require_both_classes: bool = False,
) -> tuple[list[int], list[float]]:
    """Return validated copies of the inputs, or raise ``ValueError``."""
    y = list(y_true)
    s = [float(v) for v in y_score]
    if len(y) != len(s):
        raise ValueError(f"length mismatch: y_true={len(y)}, y_score={len(s)}")
    if not y:
        raise ValueError("empty input: at least one case is required")
    for v in y:
        if v not in (0, 1):
            raise ValueError(f"y_true must contain only 0/1, got {v!r}")
    for v in s:
        if not math.isfinite(v):
            raise ValueError(f"y_score must be finite, got {v!r}")
        if require_probability and not 0.0 <= v <= 1.0:
            raise ValueError(f"y_score must be a probability in [0, 1], got {v!r}")
    if require_both_classes and (sum(y) == 0 or sum(y) == len(y)):
        raise ValueError("both classes (0 and 1) are required for this metric")
    return y, s


def roc_auc(y_true: Sequence[int], y_score: Sequence[float]) -> float:
    """Area under the ROC curve, rank-based (Mann–Whitney U), ties handled.

    With average ranks ``R_i`` (1-based, tied scores share the mean rank)::

        AUC = (sum of R_i over positives - n_pos * (n_pos + 1) / 2)
              / (n_pos * n_neg)

    This equals ``P(score_pos > score_neg) + 0.5 * P(score_pos == score_neg)``.
    """
    y, s = _validate(y_true, y_score, require_both_classes=True)
    order = sorted(range(len(s)), key=lambda i: s[i])
    ranks = [0.0] * len(s)
    i = 0
    while i < len(order):
        j = i
        while j + 1 < len(order) and s[order[j + 1]] == s[order[i]]:
            j += 1
        # Average of the 1-based ranks i+1 .. j+1.
        avg_rank = (i + 1 + j + 1) / 2.0
        for k in range(i, j + 1):
            ranks[order[k]] = avg_rank
        i = j + 1
    n_pos = sum(y)
    n_neg = len(y) - n_pos
    rank_sum_pos = sum(r for r, label in zip(ranks, y) if label == 1)
    return (rank_sum_pos - n_pos * (n_pos + 1) / 2.0) / (n_pos * n_neg)


def average_precision(y_true: Sequence[int], y_score: Sequence[float]) -> float:
    """Average precision (area under the precision–recall curve, step-wise).

    Scores are swept in descending order, grouping tied scores at each
    distinct threshold ``t`` (predict positive iff ``score >= t``)::

        AP = sum over thresholds t of (Recall_t - Recall_{t-1}) * Precision_t

    with ``Recall`` before the highest threshold defined as 0. This is the
    non-interpolated definition used by scikit-learn's
    ``average_precision_score``.
    """
    y, s = _validate(y_true, y_score, require_both_classes=True)
    n_pos = sum(y)
    pairs = sorted(zip(s, y), key=lambda p: p[0], reverse=True)
    tp = fp = 0
    prev_recall = 0.0
    ap = 0.0
    i = 0
    while i < len(pairs):
        j = i
        while j < len(pairs) and pairs[j][0] == pairs[i][0]:
            if pairs[j][1] == 1:
                tp += 1
            else:
                fp += 1
            j += 1
        precision = tp / (tp + fp)
        recall = tp / n_pos
        ap += (recall - prev_recall) * precision
        prev_recall = recall
        i = j
    return ap


def confusion_at_threshold(
    y_true: Sequence[int], y_score: Sequence[float], threshold: float = 0.5
) -> dict[str, int]:
    """Confusion counts at ``threshold`` (predicted positive iff score >= t)."""
    y, s = _validate(y_true, y_score)
    tp = fp = tn = fn = 0
    for label, score in zip(y, s):
        if score >= threshold:
            if label == 1:
                tp += 1
            else:
                fp += 1
        else:
            if label == 1:
                fn += 1
            else:
                tn += 1
    return {"tp": tp, "fp": fp, "tn": tn, "fn": fn}


def _ratio(numerator: float, denominator: float) -> Optional[float]:
    """``numerator / denominator``, or ``None`` when undefined (0 denominator)."""
    return numerator / denominator if denominator else None


def threshold_metrics(
    y_true: Sequence[int], y_score: Sequence[float], threshold: float = 0.5
) -> dict[str, Optional[float]]:
    """Sensitivity, specificity, PPV, NPV and friends at one threshold.

    * sensitivity (recall, TPR) = TP / (TP + FN)
    * specificity (TNR)         = TN / (TN + FP)
    * PPV (precision)           = TP / (TP + FP)
    * NPV                       = TN / (TN + FN)
    * accuracy                  = (TP + TN) / N
    * balanced accuracy         = (sensitivity + specificity) / 2
    * F1                        = 2TP / (2TP + FP + FN)
    * Youden's J                = sensitivity + specificity - 1

    Any ratio with a zero denominator is reported as ``None`` (undefined),
    never silently as 0.
    """
    c = confusion_at_threshold(y_true, y_score, threshold)
    tp, fp, tn, fn = c["tp"], c["fp"], c["tn"], c["fn"]
    sens = _ratio(tp, tp + fn)
    spec = _ratio(tn, tn + fp)
    balanced = (
        (sens + spec) / 2.0 if sens is not None and spec is not None else None
    )
    youden = sens + spec - 1.0 if sens is not None and spec is not None else None
    return {
        "threshold": float(threshold),
        "tp": tp,
        "fp": fp,
        "tn": tn,
        "fn": fn,
        "sensitivity": sens,
        "specificity": spec,
        "ppv": _ratio(tp, tp + fp),
        "npv": _ratio(tn, tn + fn),
        "accuracy": (tp + tn) / (tp + fp + tn + fn),
        "balanced_accuracy": balanced,
        "f1": _ratio(2 * tp, 2 * tp + fp + fn),
        "youden_j": youden,
    }


def youden_threshold(
    y_true: Sequence[int], y_score: Sequence[float]
) -> dict[str, Optional[float]]:
    """Threshold maximising Youden's J = sensitivity + specificity - 1.

    Candidate thresholds are the distinct observed scores. Ties in J are
    broken by higher specificity, then by the lower threshold, so the result
    is deterministic. Returns the full :func:`threshold_metrics` dict at the
    chosen threshold.
    """
    y, s = _validate(y_true, y_score, require_both_classes=True)
    best: Optional[dict[str, Optional[float]]] = None
    best_key: Optional[tuple[float, float, float]] = None
    for t in sorted(set(s)):
        m = threshold_metrics(y, s, t)
        # Both classes exist, so sensitivity/specificity/J are defined.
        key = (m["youden_j"], m["specificity"], -t)  # type: ignore[operator]
        if best_key is None or key > best_key:
            best_key, best = key, m
    assert best is not None  # s is non-empty
    return best


def brier_score(y_true: Sequence[int], y_score: Sequence[float]) -> float:
    """Brier score: ``mean((p_i - y_i)^2)``. Lower is better; 0 is perfect."""
    y, s = _validate(y_true, y_score, require_probability=True)
    return sum((p - label) ** 2 for label, p in zip(y, s)) / len(y)


def calibration_bins(
    y_true: Sequence[int], y_score: Sequence[float], n_bins: int = 10
) -> list[dict[str, Optional[float]]]:
    """Equal-width calibration table over ``[0, 1]``.

    Bin ``b`` covers ``[b/n_bins, (b+1)/n_bins)``; the last bin also includes
    exactly 1.0. Each row reports the bin edges, count, mean predicted
    probability and observed positive rate (``None`` for empty bins).
    """
    if n_bins < 1:
        raise ValueError("n_bins must be >= 1")
    y, s = _validate(y_true, y_score, require_probability=True)
    counts = [0] * n_bins
    pred_sums = [0.0] * n_bins
    pos_sums = [0] * n_bins
    for label, p in zip(y, s):
        b = min(int(p * n_bins), n_bins - 1)
        counts[b] += 1
        pred_sums[b] += p
        pos_sums[b] += label
    rows: list[dict[str, Optional[float]]] = []
    for b in range(n_bins):
        rows.append(
            {
                "bin_lower": b / n_bins,
                "bin_upper": (b + 1) / n_bins,
                "count": counts[b],
                "mean_predicted": _ratio(pred_sums[b], counts[b]),
                "observed_rate": _ratio(pos_sums[b], counts[b]),
            }
        )
    return rows


def expected_calibration_error(
    y_true: Sequence[int], y_score: Sequence[float], n_bins: int = 10
) -> float:
    """Expected calibration error (ECE) with equal-width bins.

    ``ECE = sum_b (n_b / N) * |mean_predicted_b - observed_rate_b|``
    over non-empty bins.
    """
    bins = calibration_bins(y_true, y_score, n_bins=n_bins)
    n = sum(int(b["count"]) for b in bins)  # type: ignore[arg-type]
    return sum(
        (b["count"] / n) * abs(b["mean_predicted"] - b["observed_rate"])  # type: ignore[operator]
        for b in bins
        if b["count"]
    )


def decision_curve(
    y_true: Sequence[int],
    y_score: Sequence[float],
    thresholds: Optional[Sequence[float]] = None,
) -> list[dict[str, float]]:
    """Decision curve analysis: net benefit across threshold probabilities.

    At threshold probability ``pt`` (the risk at which a clinician is
    indifferent between treating and not treating)::

        net benefit (model)     = TP/N - (FP/N) * pt/(1-pt)
        net benefit (treat all) = prevalence - (1-prevalence) * pt/(1-pt)
        net benefit (treat none)= 0

    where TP/FP come from predicting positive iff ``score >= pt``.
    Thresholds must lie in the open interval (0, 1).
    """
    y, s = _validate(y_true, y_score, require_probability=True)
    if thresholds is None:
        thresholds = [i / 100 for i in range(5, 55, 5)]  # 0.05 .. 0.50
    n = len(y)
    prevalence = sum(y) / n
    rows: list[dict[str, float]] = []
    for pt in thresholds:
        if not 0.0 < pt < 1.0:
            raise ValueError(f"decision-curve thresholds must be in (0, 1), got {pt}")
        c = confusion_at_threshold(y, s, pt)
        odds = pt / (1.0 - pt)
        rows.append(
            {
                "threshold": float(pt),
                "net_benefit_model": c["tp"] / n - (c["fp"] / n) * odds,
                "net_benefit_treat_all": prevalence - (1.0 - prevalence) * odds,
                "net_benefit_treat_none": 0.0,
            }
        )
    return rows


def subgroup_metrics(
    y_true: Sequence[int],
    y_score: Sequence[float],
    subgroups: Sequence[str],
    threshold: float = 0.5,
) -> dict[str, dict[str, Optional[float]]]:
    """Per-subgroup summary: n, prevalence, AUC, threshold metrics, Brier.

    AUC is ``None`` for a subgroup containing a single class (undefined),
    rather than raising, so one small subgroup cannot sink the whole report.
    Groups are returned sorted by label for deterministic output.
    """
    y, s = _validate(y_true, y_score, require_probability=True)
    groups = [str(g) for g in subgroups]
    if len(groups) != len(y):
        raise ValueError(
            f"length mismatch: y_true={len(y)}, subgroups={len(groups)}"
        )
    result: dict[str, dict[str, Optional[float]]] = {}
    for name in sorted(set(groups)):
        idx = [i for i, g in enumerate(groups) if g == name]
        gy = [y[i] for i in idx]
        gs = [s[i] for i in idx]
        m = threshold_metrics(gy, gs, threshold)
        auc: Optional[float] = None
        if 0 < sum(gy) < len(gy):
            auc = roc_auc(gy, gs)
        result[name] = {
            "n": len(idx),
            "prevalence": sum(gy) / len(gy),
            "roc_auc": auc,
            "sensitivity": m["sensitivity"],
            "specificity": m["specificity"],
            "ppv": m["ppv"],
            "npv": m["npv"],
            "brier": brier_score(gy, gs),
        }
    return result
