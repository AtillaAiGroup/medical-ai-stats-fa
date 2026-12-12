"""CSV parsing, synthetic-data labelling, report, CLI and web rendering."""

import json
import tempfile
from contextlib import contextmanager
from pathlib import Path

from medical_ai_stats_fa.cli import main
from medical_ai_stats_fa.data import (
    parse_csv_text,
    synthetic_csv_text,
    synthetic_dataset,
)
from medical_ai_stats_fa.report import evaluate_dataset, render_markdown
from medical_ai_stats_fa.web import render_page


@contextmanager
def raises_value_error():
    try:
        yield
    except ValueError:
        return
    raise AssertionError("expected ValueError")


def test_parse_csv_with_subgroup_and_second_model():
    ds = parse_csv_text(
        "y_true,y_score,y_score_2,subgroup\n"
        "1,0.9,0.8,site-A\n0,0.1,0.2,site-B\n1,0.7,0.6,site-A\n0,0.3,0.4,site-B\n",
        subgroup_col="subgroup",
        score2_col="y_score_2",
    )
    assert ds.y_true == [1, 0, 1, 0]
    assert ds.subgroups == ["site-A", "site-B", "site-A", "site-B"]
    assert ds.y_score_2 == [0.8, 0.2, 0.6, 0.4]
    assert ds.synthetic is False


def test_parse_csv_rejects_bad_inputs():
    with raises_value_error():  # missing y_score
        parse_csv_text("y_true,score\n1,0.9\n0,0.1\n")
    with raises_value_error():  # probability outside [0, 1]
        parse_csv_text("y_true,y_score\n1,1.5\n0,0.1\n")
    with raises_value_error():  # single class
        parse_csv_text("y_true,y_score\n1,0.9\n1,0.8\n")
    with raises_value_error():  # non-binary label
        parse_csv_text("y_true,y_score\n2,0.9\n0,0.1\n")


def test_synthetic_data_is_labelled_and_deterministic():
    text = synthetic_csv_text(n=60, seed=42)
    assert text.startswith("# SYNTHETIC")
    ds = parse_csv_text(text, subgroup_col="subgroup", score2_col="y_score_2")
    assert ds.synthetic is True
    assert len(ds.y_true) == 60
    a = synthetic_dataset(n=60, seed=42)
    b = synthetic_dataset(n=60, seed=42)
    assert a.y_true == b.y_true and a.y_score == b.y_score
    assert all(0.0 <= s <= 1.0 for s in a.y_score)
    assert set(a.subgroups or []) <= {"site-A", "site-B"}


def test_evaluate_and_markdown_report():
    ds = synthetic_dataset(n=240, seed=42)
    result = evaluate_dataset(ds, threshold=0.5, n_bootstrap=200, seed=42)
    # JSON-serialisable with strict NaN handling.
    json.dumps(result, allow_nan=False)
    md = render_markdown(result)
    assert "SYNTHETIC DEMO DATA" in md
    for heading in ("## Overview", "## Calibration bins",
                    "## Decision curve", "## Subgroup metrics",
                    "## DeLong test", "Bootstrap 95%"):
        assert heading in md, heading
    assert "site-A" in md and "site-B" in md
    assert "atillai.ir" in md


def test_cli_demo_json_and_csv_outputs():
    with tempfile.TemporaryDirectory() as tmp:
        report = Path(tmp) / "report.json"
        csv_path = Path(tmp) / "synthetic.csv"
        rc = main(["demo", "--n", "120", "--bootstrap", "100",
                   "--format", "json", "--output", str(report),
                   "--csv", str(csv_path)])
        assert rc == 0
        data = json.loads(report.read_text(encoding="utf-8"))
        assert data["synthetic"] is True and data["n"] == 120
        assert data["delong"] is not None and data["subgroups"]
        assert csv_path.read_text(encoding="utf-8").startswith("# SYNTHETIC")


def test_cli_evaluate_markdown_and_error_code():
    with tempfile.TemporaryDirectory() as tmp:
        csv_path = Path(tmp) / "data.csv"
        csv_path.write_text(
            "y_true,y_score,subgroup\n"
            "1,0.9,A\n0,0.1,A\n1,0.8,B\n0,0.2,B\n1,0.6,B\n0,0.4,A\n",
            encoding="utf-8",
        )
        out = Path(tmp) / "report.md"
        rc = main(["evaluate", str(csv_path), "--subgroup", "subgroup",
                   "--bootstrap", "50", "--output", str(out)])
        assert rc == 0
        md = out.read_text(encoding="utf-8")
        assert "ROC AUC" in md and "SYNTHETIC" not in md
        # Missing file -> clean error code 2, no traceback.
        assert main(["evaluate", str(Path(tmp) / "nope.csv")]) == 2


def test_web_page_is_rtl_and_escapes_input():
    page = render_page(csv_text="<script>alert(1)</script>")
    assert 'dir="rtl"' in page and 'lang="fa"' in page
    assert "<script>alert(1)</script>" not in page.replace(
        "<script>\ndocument", ""  # the page's own file-reader script
    )
    assert "&lt;script&gt;" in page


def test_web_page_renders_results():
    ds = synthetic_dataset(n=120, seed=42)
    result = evaluate_dataset(ds, threshold=0.5)
    page = render_page(result=result)
    assert "نتایج ارزیابی" in page
    assert "ROC AUC" in page
    assert "SYNTHETIC" in page  # synthetic banner shown in the UI too
    assert "site-A" in page
