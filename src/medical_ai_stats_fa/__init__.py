"""medical-ai-stats-fa: rigorous ML evaluation for medical tabular data.

Pure standard-library Python (>= 3.10), zero dependencies. ROC/PR AUC,
threshold metrics, calibration, bootstrap CIs, decision curve analysis,
subgroup metrics and the DeLong test — with formulas documented in each
function's docstring.

Honest scope: this is an evaluation-toolkit demo by AtillAI
(https://atillai.ir), not a medical device. Demo data is synthetic and
labelled as such wherever it appears.
"""

from .bootstrap import bootstrap_metrics
from .data import Dataset, load_csv, parse_csv_text, synthetic_dataset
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
from .report import evaluate_dataset, render_markdown

__version__ = "0.1.0"

__all__ = [
    "__version__",
    "Dataset",
    "average_precision",
    "bootstrap_metrics",
    "brier_score",
    "calibration_bins",
    "decision_curve",
    "delong_test",
    "evaluate_dataset",
    "expected_calibration_error",
    "load_csv",
    "parse_csv_text",
    "render_markdown",
    "roc_auc",
    "subgroup_metrics",
    "synthetic_dataset",
    "threshold_metrics",
    "youden_threshold",
]
