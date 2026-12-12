"""Assemble a full evaluation (dict) and render it as a Markdown report."""

from __future__ import annotations

from typing import Optional

from .bootstrap import bootstrap_metrics
from .data import Dataset
from .delong import delong_test
from .metrics import (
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

__all__ = ["evaluate_dataset", "render_markdown"]


def evaluate_dataset(
    ds: Dataset,
    threshold: float = 0.5,
    n_bootstrap: int = 0,
    seed: int = 42,
    n_bins: int = 10,
) -> dict:
    """Run the full evaluation battery and return a JSON-serialisable dict.

    ``n_bootstrap=0`` skips bootstrap CIs. The DeLong comparison runs only
    when the dataset carries a second model's scores (``y_score_2``), and
    subgroup metrics only when subgroups are present.
    """
    y, s = ds.y_true, ds.y_score
    result: dict = {
        "synthetic": ds.synthetic,
        "n": len(y),
        "n_pos": sum(y),
        "n_neg": len(y) - sum(y),
        "prevalence": sum(y) / len(y),
        "threshold": threshold,
        "roc_auc": roc_auc(y, s),
        "average_precision": average_precision(y, s),
        "brier_score": brier_score(y, s),
        "ece": expected_calibration_error(y, s, n_bins=n_bins),
        "threshold_metrics": threshold_metrics(y, s, threshold),
        "youden": youden_threshold(y, s),
        "calibration_bins": calibration_bins(y, s, n_bins=n_bins),
        "decision_curve": decision_curve(y, s),
        "bootstrap": (
            bootstrap_metrics(
                y, s, threshold=threshold, n_bootstrap=n_bootstrap, seed=seed
            )
            if n_bootstrap > 0
            else None
        ),
        "subgroups": (
            subgroup_metrics(y, s, ds.subgroups, threshold=threshold)
            if ds.subgroups is not None
            else None
        ),
        "delong": (
            delong_test(y, s, ds.y_score_2) if ds.y_score_2 is not None else None
        ),
    }
    return result


def _fmt(value: Optional[float], digits: int = 4) -> str:
    return "—" if value is None else f"{value:.{digits}f}"


def render_markdown(result: dict, title: str = "Medical ML evaluation report") -> str:
    """Render :func:`evaluate_dataset` output as a Markdown report."""
    lines: list[str] = [f"# {title}", ""]
    if result.get("synthetic"):
        lines += [
            "> **SYNTHETIC DEMO DATA** — generated for demonstration only; "
            "not patients and not clinical evidence.",
            "",
        ]
    lines += [
        "## Overview",
        "",
        "| Quantity | Value |",
        "|---|---|",
        f"| Cases (N) | {result['n']} |",
        f"| Positives | {result['n_pos']} |",
        f"| Negatives | {result['n_neg']} |",
        f"| Prevalence | {_fmt(result['prevalence'])} |",
        f"| Operating threshold | {_fmt(result['threshold'], 3)} |",
        "",
        "## Discrimination & calibration",
        "",
        "| Metric | Value |",
        "|---|---|",
        f"| ROC AUC | {_fmt(result['roc_auc'])} |",
        f"| Average precision (PR AUC) | {_fmt(result['average_precision'])} |",
        f"| Brier score | {_fmt(result['brier_score'])} |",
        f"| Expected calibration error (ECE) | {_fmt(result['ece'])} |",
        "",
    ]

    boot = result.get("bootstrap")
    if boot:
        lines += [
            "### Bootstrap 95% confidence intervals (percentile, seeded)",
            "",
            "| Metric | Estimate | 95% CI | Valid resamples |",
            "|---|---|---|---|",
        ]
        for name in ("roc_auc", "sensitivity", "specificity"):
            b = boot[name]
            lines.append(
                f"| {name} | {_fmt(b['estimate'])} | "
                f"[{_fmt(b['ci_lower'])}, {_fmt(b['ci_upper'])}] | "
                f"{b['n_valid']}/{b['n_bootstrap']} (seed {b['seed']}) |"
            )
        lines.append("")

    m = result["threshold_metrics"]
    lines += [
        f"## Threshold metrics (threshold = {_fmt(m['threshold'], 3)})",
        "",
        f"Confusion: TP={m['tp']}, FP={m['fp']}, TN={m['tn']}, FN={m['fn']}",
        "",
        "| Metric | Value |",
        "|---|---|",
        f"| Sensitivity | {_fmt(m['sensitivity'])} |",
        f"| Specificity | {_fmt(m['specificity'])} |",
        f"| PPV (precision) | {_fmt(m['ppv'])} |",
        f"| NPV | {_fmt(m['npv'])} |",
        f"| Accuracy | {_fmt(m['accuracy'])} |",
        f"| Balanced accuracy | {_fmt(m['balanced_accuracy'])} |",
        f"| F1 | {_fmt(m['f1'])} |",
        f"| Youden's J | {_fmt(m['youden_j'])} |",
        "",
    ]
    yd = result["youden"]
    lines += [
        f"Youden-optimal threshold on this data: **{_fmt(yd['threshold'], 3)}** "
        f"(J = {_fmt(yd['youden_j'])}, sensitivity {_fmt(yd['sensitivity'])}, "
        f"specificity {_fmt(yd['specificity'])}). "
        "Choosing a threshold on the evaluation set itself is optimistic; "
        "pre-specify it on validation data for clinical use.",
        "",
        "## Calibration bins",
        "",
        "| Bin | Count | Mean predicted | Observed rate |",
        "|---|---|---|---|",
    ]
    for b in result["calibration_bins"]:
        lines.append(
            f"| [{_fmt(b['bin_lower'], 2)}, {_fmt(b['bin_upper'], 2)}) | "
            f"{b['count']} | {_fmt(b['mean_predicted'])} | "
            f"{_fmt(b['observed_rate'])} |"
        )
    lines += [
        "",
        "## Decision curve (net benefit)",
        "",
        "| Threshold prob. | Model | Treat all | Treat none |",
        "|---|---|---|---|",
    ]
    for row in result["decision_curve"]:
        lines.append(
            f"| {_fmt(row['threshold'], 2)} | "
            f"{_fmt(row['net_benefit_model'])} | "
            f"{_fmt(row['net_benefit_treat_all'])} | "
            f"{_fmt(row['net_benefit_treat_none'])} |"
        )
    lines.append("")

    subgroups = result.get("subgroups")
    if subgroups:
        lines += [
            "## Subgroup metrics",
            "",
            "| Subgroup | N | Prevalence | ROC AUC | Sensitivity | "
            "Specificity | PPV | NPV | Brier |",
            "|---|---|---|---|---|---|---|---|---|",
        ]
        for name, g in subgroups.items():
            lines.append(
                f"| {name} | {g['n']} | {_fmt(g['prevalence'])} | "
                f"{_fmt(g['roc_auc'])} | {_fmt(g['sensitivity'])} | "
                f"{_fmt(g['specificity'])} | {_fmt(g['ppv'])} | "
                f"{_fmt(g['npv'])} | {_fmt(g['brier'])} |"
            )
        lines.append("")

    dl = result.get("delong")
    if dl:
        lines += [
            "## DeLong test (model 1 vs model 2, paired AUCs)",
            "",
            "| Quantity | Value |",
            "|---|---|",
            f"| AUC model 1 | {_fmt(dl['auc_1'])} |",
            f"| AUC model 2 | {_fmt(dl['auc_2'])} |",
            f"| Difference | {_fmt(dl['difference'])} |",
            f"| 95% CI of difference | [{_fmt(dl['ci_lower'])}, "
            f"{_fmt(dl['ci_upper'])}] |",
            f"| z | {_fmt(dl['z'], 3)} |",
            f"| p-value (two-sided) | {_fmt(dl['p_value'])} |",
            "",
        ]

    lines += [
        "---",
        "",
        "_Generated by `medical-ai-stats-fa` (AtillAI sample code, "
        "https://atillai.ir). Evaluation toolkit demo — not a medical device "
        "and not a substitute for clinical validation._",
        "",
    ]
    return "\n".join(lines)
