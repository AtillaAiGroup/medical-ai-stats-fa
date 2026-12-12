"""Hand-computed expected values for the core metrics.

Every expected number below is derived in the comment next to it, not copied
from the implementation's output.
"""

import math
from contextlib import contextmanager

from medical_ai_stats_fa.metrics import (
    average_precision,
    brier_score,
    calibration_bins,
    decision_curve,
    expected_calibration_error,
    roc_auc,
    subgroup_metrics,
    threshold_metrics,
    youden_threshold,
)


@contextmanager
def raises_value_error():
    try:
        yield
    except ValueError:
        return
    raise AssertionError("expected ValueError")


def approx(a, b, tol=1e-12):
    assert a is not None and math.isclose(a, b, rel_tol=0.0, abs_tol=tol), (a, b)


# --- ROC AUC ---------------------------------------------------------------

def test_auc_perfect():
    assert roc_auc([0, 0, 1, 1], [0.1, 0.2, 0.8, 0.9]) == 1.0


def test_auc_reversed():
    assert roc_auc([0, 0, 1, 1], [0.9, 0.8, 0.2, 0.1]) == 0.0


def test_auc_all_tied_is_half():
    # One pair, tied: psi = 0.5.
    assert roc_auc([0, 1], [0.5, 0.5]) == 0.5


def test_auc_partial_ties():
    # Positives {0.5, 0.9}, negatives {0.5, 0.5}:
    # pairs score 0.5 + 0.5 + 1 + 1 = 3 out of 4 -> 0.75.
    approx(roc_auc([0, 0, 1, 1], [0.5, 0.5, 0.5, 0.9]), 0.75)


def test_auc_hand_computed():
    # Positives {0.35, 0.8}, negatives {0.1, 0.4}:
    # 0.35 beats 0.1 only (1), 0.8 beats both (2) -> 3/4 = 0.75.
    approx(roc_auc([0, 0, 1, 1], [0.1, 0.4, 0.35, 0.8]), 0.75)


def test_auc_single_class_raises():
    with raises_value_error():
        roc_auc([1, 1], [0.9, 0.8])


# --- Average precision ------------------------------------------------------

def test_average_precision_perfect():
    assert average_precision([1, 1, 0, 0], [0.9, 0.8, 0.2, 0.1]) == 1.0


def test_average_precision_hand_computed():
    # Thresholds 0.9: P=1, R=1/2 -> +1/2. 0.8: P=1/2, R=1/2 -> +0.
    # 0.7: P=2/3, R=1 -> +(1/2)(2/3)=1/3. Total 5/6.
    approx(average_precision([1, 0, 1], [0.9, 0.8, 0.7]), 5 / 6)


def test_average_precision_ties_grouped():
    # Both tied at 0.5: one threshold, P=1/2, R=1 -> AP=1/2 regardless of
    # the order rows happen to be stored in.
    approx(average_precision([1, 0], [0.5, 0.5]), 0.5)
    approx(average_precision([0, 1], [0.5, 0.5]), 0.5)


# --- Threshold metrics ------------------------------------------------------

def test_threshold_metrics_hand_computed():
    # thr=0.5: TP=1 (0.9), FN=1 (0.4), FP=1 (0.6), TN=1 (0.1).
    m = threshold_metrics([1, 1, 0, 0], [0.9, 0.4, 0.6, 0.1], 0.5)
    assert (m["tp"], m["fp"], m["tn"], m["fn"]) == (1, 1, 1, 1)
    for key in ("sensitivity", "specificity", "ppv", "npv",
                "accuracy", "balanced_accuracy", "f1"):
        approx(m[key], 0.5)
    approx(m["youden_j"], 0.0)


def test_threshold_metrics_undefined_ppv_is_none():
    # Nobody predicted positive: PPV undefined (None, not 0);
    # NPV = TN/(TN+FN) = 1/2, sensitivity 0, specificity 1.
    m = threshold_metrics([1, 0], [0.1, 0.2], 0.5)
    assert m["ppv"] is None
    approx(m["npv"], 0.5)
    approx(m["sensitivity"], 0.0)
    approx(m["specificity"], 1.0)


def test_youden_threshold_perfect_separation():
    m = youden_threshold([0, 0, 1, 1], [0.1, 0.4, 0.6, 0.9])
    approx(m["threshold"], 0.6)
    approx(m["youden_j"], 1.0)


def test_youden_tie_break_prefers_higher_specificity():
    # t=0.5: sens=1, spec=1/2, J=1/2. t=0.9: sens=1/2, spec=1, J=1/2.
    # Tie in J -> higher specificity wins -> t=0.9.
    m = youden_threshold([0, 0, 1, 1], [0.2, 0.8, 0.5, 0.9])
    approx(m["threshold"], 0.9)
    approx(m["specificity"], 1.0)


# --- Calibration ------------------------------------------------------------

def test_brier_hand_computed():
    # ((0.9-1)^2 + (0.1-0)^2)/2 = (0.01+0.01)/2 = 0.01.
    approx(brier_score([1, 0], [0.9, 0.1]), 0.01)
    # Coin-flip probabilities: (0.25+0.25)/2 = 0.25.
    approx(brier_score([1, 0], [0.5, 0.5]), 0.25)


def test_brier_rejects_non_probability():
    with raises_value_error():
        brier_score([1, 0], [1.2, 0.1])


def test_ece_hand_computed():
    # 10 bins: 0.9 in bin 9 (mean .9, observed 1, weight 1/2),
    # 0.1 in bin 1 (mean .1, observed 0, weight 1/2) -> ECE = .05+.05 = .1.
    approx(expected_calibration_error([1, 0], [0.9, 0.1], n_bins=10), 0.1)
    # 2 bins: upper mean .75 obs 1; lower mean .25 obs 0 -> .125+.125=.25.
    approx(expected_calibration_error([1, 0], [0.75, 0.25], n_bins=2), 0.25)


def test_calibration_bins_edges_and_empty():
    bins = calibration_bins([1, 0], [1.0, 0.0], n_bins=10)
    assert bins[0]["count"] == 1          # 0.0 -> first bin
    assert bins[-1]["count"] == 1         # 1.0 -> last bin (inclusive)
    approx(bins[-1]["mean_predicted"], 1.0)
    approx(bins[-1]["observed_rate"], 1.0)
    assert bins[5]["count"] == 0
    assert bins[5]["mean_predicted"] is None
    assert bins[5]["observed_rate"] is None


# --- Decision curve ---------------------------------------------------------

def test_decision_curve_hand_computed():
    y, s = [1, 1, 0, 0], [0.9, 0.4, 0.6, 0.1]
    rows = {r["threshold"]: r for r in decision_curve(y, s, [0.25, 0.5])}
    # pt=0.5, odds=1: TP=1, FP=1, N=4 -> NB = 1/4 - 1/4 = 0.
    # Treat-all: prevalence 1/2 - (1/2)*1 = 0. Treat-none: 0.
    approx(rows[0.5]["net_benefit_model"], 0.0)
    approx(rows[0.5]["net_benefit_treat_all"], 0.0)
    approx(rows[0.5]["net_benefit_treat_none"], 0.0)
    # pt=0.25, odds=1/3: TP=2, FP=1 -> NB = 2/4 - (1/4)(1/3) = 5/12.
    # Treat-all: 1/2 - (1/2)(1/3) = 1/3.
    approx(rows[0.25]["net_benefit_model"], 5 / 12)
    approx(rows[0.25]["net_benefit_treat_all"], 1 / 3)


def test_decision_curve_perfect_model_equals_prevalence():
    # TP=1, FP=0, N=2 -> NB = prevalence = 0.5 at any threshold in (0.1, 0.9).
    (row,) = decision_curve([1, 0], [0.9, 0.1], [0.5])
    approx(row["net_benefit_model"], 0.5)
    approx(row["net_benefit_treat_all"], 0.0)


def test_decision_curve_rejects_endpoint_thresholds():
    with raises_value_error():
        decision_curve([1, 0], [0.9, 0.1], [0.0])
    with raises_value_error():
        decision_curve([1, 0], [0.9, 0.1], [1.0])


# --- Subgroups --------------------------------------------------------------

def test_subgroup_metrics_and_single_class_group():
    y = [1, 0, 1, 1]
    s = [0.9, 0.1, 0.8, 0.7]
    g = ["A", "A", "B", "B"]
    out = subgroup_metrics(y, s, g, threshold=0.5)
    assert list(out) == ["A", "B"]  # sorted, deterministic
    approx(out["A"]["roc_auc"], 1.0)
    approx(out["A"]["prevalence"], 0.5)
    # Group B has no negatives: AUC/specificity undefined, not an exception.
    assert out["B"]["roc_auc"] is None
    assert out["B"]["specificity"] is None
    approx(out["B"]["sensitivity"], 1.0)
    approx(out["B"]["prevalence"], 1.0)
