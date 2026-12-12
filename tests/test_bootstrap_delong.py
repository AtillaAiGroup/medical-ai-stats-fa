"""Bootstrap reproducibility and DeLong sanity checks."""

import math

from medical_ai_stats_fa.bootstrap import bootstrap_metrics, percentile
from medical_ai_stats_fa.data import synthetic_dataset
from medical_ai_stats_fa.delong import delong_test
from medical_ai_stats_fa.metrics import roc_auc


def approx(a, b, tol=1e-12):
    assert a is not None and math.isclose(a, b, rel_tol=0.0, abs_tol=tol), (a, b)


def test_percentile_linear_interpolation():
    # Type-7: position q*(n-1). [0,10], q=.25 -> 2.5. [1,2,3,4] median 2.5.
    approx(percentile([0.0, 10.0], 0.25), 2.5)
    approx(percentile([1.0, 2.0, 3.0, 4.0], 0.5), 2.5)
    approx(percentile([1.0, 2.0, 3.0, 4.0], 0.0), 1.0)
    approx(percentile([1.0, 2.0, 3.0, 4.0], 1.0), 4.0)


def test_bootstrap_reproducible_with_seed():
    ds = synthetic_dataset(n=120, seed=7)
    a = bootstrap_metrics(ds.y_true, ds.y_score, n_bootstrap=200, seed=42)
    b = bootstrap_metrics(ds.y_true, ds.y_score, n_bootstrap=200, seed=42)
    assert a == b  # same seed -> identical intervals, bit for bit


def test_bootstrap_different_seed_differs():
    ds = synthetic_dataset(n=120, seed=7)
    a = bootstrap_metrics(ds.y_true, ds.y_score, n_bootstrap=200, seed=42)
    c = bootstrap_metrics(ds.y_true, ds.y_score, n_bootstrap=200, seed=123)
    assert a["roc_auc"] != c["roc_auc"]


def test_bootstrap_ci_brackets_estimate_and_is_ordered():
    ds = synthetic_dataset(n=240, seed=42)
    out = bootstrap_metrics(ds.y_true, ds.y_score, n_bootstrap=500, seed=42)
    for name in ("roc_auc", "sensitivity", "specificity"):
        r = out[name]
        assert r["n_valid"] == 500  # no single-class resamples at this size
        assert 0.0 <= r["ci_lower"] <= r["estimate"] <= r["ci_upper"] <= 1.0
    approx(out["roc_auc"]["estimate"], roc_auc(ds.y_true, ds.y_score))


def test_bootstrap_perfect_separation_ci_is_degenerate():
    y = [0, 0, 0, 1, 1, 1]
    s = [0.1, 0.2, 0.3, 0.7, 0.8, 0.9]
    out = bootstrap_metrics(y, s, threshold=0.5, n_bootstrap=100, seed=1)
    # Every resample with both classes still separates perfectly.
    approx(out["roc_auc"]["ci_lower"], 1.0)
    approx(out["roc_auc"]["ci_upper"], 1.0)
    approx(out["sensitivity"]["ci_lower"], 1.0)
    approx(out["specificity"]["ci_upper"], 1.0)


def test_delong_identical_models():
    ds = synthetic_dataset(n=120, seed=3)
    r = delong_test(ds.y_true, ds.y_score, ds.y_score)
    approx(r["difference"], 0.0)
    approx(r["se_difference"], 0.0)
    approx(r["z"], 0.0)
    approx(r["p_value"], 1.0)


def test_delong_perfect_vs_reversed():
    y = [0, 0, 1, 1]
    r = delong_test(y, [0.1, 0.2, 0.8, 0.9], [0.9, 0.8, 0.2, 0.1])
    approx(r["auc_1"], 1.0)
    approx(r["auc_2"], 0.0)
    approx(r["difference"], 1.0)
    # Structural components are constant -> variance 0 -> z=inf, p=0.
    assert math.isinf(r["z"]) and r["z"] > 0
    approx(r["p_value"], 0.0)


def test_delong_sanity_on_synthetic():
    ds = synthetic_dataset(n=240, seed=42)
    assert ds.y_score_2 is not None
    r = delong_test(ds.y_true, ds.y_score, ds.y_score_2)
    # AUCs agree with the independent rank-based implementation.
    approx(r["auc_1"], roc_auc(ds.y_true, ds.y_score), tol=1e-9)
    approx(r["auc_2"], roc_auc(ds.y_true, ds.y_score_2), tol=1e-9)
    approx(r["difference"], r["auc_1"] - r["auc_2"])
    assert r["se_difference"] > 0
    assert r["ci_lower"] <= r["difference"] <= r["ci_upper"]
    assert 0.0 <= r["p_value"] <= 1.0
    # z has the same sign as the difference (or both are zero).
    assert (r["z"] > 0) == (r["difference"] > 0) or r["difference"] == 0
    assert r["n_pos"] + r["n_neg"] == 240
