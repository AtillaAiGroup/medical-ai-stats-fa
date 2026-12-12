"""CSV loading and clearly-labelled synthetic demo data.

CSV format: a header row containing at least ``y_true`` (0/1) and ``y_score``
(probability in [0, 1]). Optional columns: a subgroup column (any name, via
``--subgroup``) and a second model's scores for the DeLong test
(``--score2-col``). Lines starting with ``#`` are treated as comments, which
is how the synthetic example files carry their "SYNTHETIC DATA" label inside
the file itself.
"""

from __future__ import annotations

import csv
import io
import random
from dataclasses import dataclass
from pathlib import Path
from typing import Optional, Union

__all__ = ["Dataset", "load_csv", "parse_csv_text", "synthetic_dataset", "synthetic_csv_text"]


@dataclass
class Dataset:
    """Parsed evaluation data."""

    y_true: list[int]
    y_score: list[float]
    subgroups: Optional[list[str]] = None
    y_score_2: Optional[list[float]] = None
    synthetic: bool = False


def parse_csv_text(
    text: str,
    *,
    y_true_col: str = "y_true",
    y_score_col: str = "y_score",
    subgroup_col: Optional[str] = None,
    score2_col: Optional[str] = None,
) -> Dataset:
    """Parse CSV text into a :class:`Dataset`, with line-numbered errors."""
    synthetic = any(
        line.lstrip().startswith("#") and "SYNTHETIC" in line.upper()
        for line in text.splitlines()
    )
    lines = [
        line for line in text.splitlines() if not line.lstrip().startswith("#")
    ]
    reader = csv.DictReader(io.StringIO("\n".join(lines)))
    if reader.fieldnames is None:
        raise ValueError("CSV has no header row")
    fields = [f.strip() for f in reader.fieldnames if f is not None]
    required = [y_true_col, y_score_col]
    if subgroup_col:
        required.append(subgroup_col)
    if score2_col:
        required.append(score2_col)
    missing = [c for c in required if c not in fields]
    if missing:
        raise ValueError(
            f"CSV is missing required column(s) {missing}; found {fields}"
        )

    y_true: list[int] = []
    y_score: list[float] = []
    subgroups: Optional[list[str]] = [] if subgroup_col else None
    y_score_2: Optional[list[float]] = [] if score2_col else None

    # DictReader rows start at file line 2 (after the header), ignoring
    # comment lines; report the data-row number for clarity.
    for row_no, row in enumerate(reader, start=1):
        if row is None or all(
            (v is None or str(v).strip() == "") for v in row.values()
        ):
            continue
        try:
            label_raw = str(row[y_true_col]).strip()
            label = int(float(label_raw)) if "." in label_raw else int(label_raw)
            score = float(str(row[y_score_col]).strip())
            score2 = (
                float(str(row[score2_col]).strip()) if score2_col else None
            )
        except (TypeError, ValueError) as exc:
            raise ValueError(f"data row {row_no}: cannot parse numbers ({exc})") from exc
        if label not in (0, 1):
            raise ValueError(f"data row {row_no}: y_true must be 0 or 1, got {label}")
        for name, value in ((y_score_col, score), (score2_col, score2)):
            if value is not None and not 0.0 <= value <= 1.0:
                raise ValueError(
                    f"data row {row_no}: {name} must be in [0, 1], got {value}"
                )
        y_true.append(label)
        y_score.append(score)
        if subgroups is not None and subgroup_col:
            subgroups.append(str(row[subgroup_col]).strip() or "(missing)")
        if y_score_2 is not None and score2 is not None:
            y_score_2.append(score2)

    if not y_true:
        raise ValueError("CSV contains no data rows")
    if sum(y_true) == 0 or sum(y_true) == len(y_true):
        raise ValueError("y_true contains a single class; AUC etc. are undefined")
    return Dataset(
        y_true=y_true,
        y_score=y_score,
        subgroups=subgroups,
        y_score_2=y_score_2,
        synthetic=synthetic,
    )


def load_csv(path: Union[str, Path], **kwargs: object) -> Dataset:
    """Load a CSV file from disk (UTF-8, BOM tolerated). See parse_csv_text."""
    text = Path(path).read_text(encoding="utf-8-sig")
    return parse_csv_text(text, **kwargs)  # type: ignore[arg-type]


def synthetic_dataset(n: int = 240, seed: int = 42) -> Dataset:
    """Generate SYNTHETIC demo data — not patients, not clinical evidence.

    Labels are Bernoulli(prevalence=0.30). Scores are Beta-distributed:
    positives ~ Beta(5, 2) (mean ≈ 0.71), negatives ~ Beta(2, 5)
    (mean ≈ 0.29), with a small downward shift for subgroup ``site-B`` so the
    subgroup table has something honest to show. A second, slightly weaker
    model score (``y_score_2``) is included so the DeLong test can be demoed.
    Everything is driven by ``random.Random(seed)``: same seed, same data.
    """
    if n < 10:
        raise ValueError("n must be >= 10 for a meaningful demo")
    rng = random.Random(seed)
    y_true: list[int] = []
    y_score: list[float] = []
    y_score_2: list[float] = []
    subgroups: list[str] = []
    for _ in range(n):
        label = 1 if rng.random() < 0.30 else 0
        site = "site-B" if rng.random() < 0.40 else "site-A"
        if label == 1:
            score = rng.betavariate(5.0, 2.0)
            score2 = rng.betavariate(4.0, 2.0)
        else:
            score = rng.betavariate(2.0, 5.0)
            score2 = rng.betavariate(2.0, 4.0)
        if site == "site-B":
            score = max(0.0, score - 0.05)
            score2 = max(0.0, score2 - 0.05)
        y_true.append(label)
        y_score.append(round(min(max(score, 0.0), 1.0), 6))
        y_score_2.append(round(min(max(score2, 0.0), 1.0), 6))
        subgroups.append(site)
    return Dataset(
        y_true=y_true,
        y_score=y_score,
        subgroups=subgroups,
        y_score_2=y_score_2,
        synthetic=True,
    )


def synthetic_csv_text(n: int = 240, seed: int = 42) -> str:
    """The synthetic demo set as CSV text, labelled inside the file."""
    ds = synthetic_dataset(n=n, seed=seed)
    out = io.StringIO()
    out.write(
        "# SYNTHETIC DEMO DATA - generated by medical-ai-stats-fa; "
        "not patients, not clinical evidence.\n"
    )
    writer = csv.writer(out)
    writer.writerow(["y_true", "y_score", "y_score_2", "subgroup"])
    assert ds.subgroups is not None and ds.y_score_2 is not None
    for label, score, score2, group in zip(
        ds.y_true, ds.y_score, ds.y_score_2, ds.subgroups
    ):
        writer.writerow([label, f"{score:.6f}", f"{score2:.6f}", group])
    return out.getvalue()
