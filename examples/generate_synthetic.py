#!/usr/bin/env python3
"""Generate the labelled SYNTHETIC example CSV (not patients, not evidence).

Usage:
    python examples/generate_synthetic.py [output.csv] [n] [seed]

Defaults: examples/synthetic_demo.csv, n=240, seed=42. The generated file
starts with a ``# SYNTHETIC DEMO DATA`` comment line, and the toolkit's CSV
loader detects that label and banners every report made from it.
"""

from __future__ import annotations

import sys
from pathlib import Path

# Allow running straight from a fresh clone without installing the package.
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from medical_ai_stats_fa.data import synthetic_csv_text  # noqa: E402


def main(argv: list[str]) -> int:
    output = Path(argv[1]) if len(argv) > 1 else Path(__file__).with_name(
        "synthetic_demo.csv"
    )
    n = int(argv[2]) if len(argv) > 2 else 240
    seed = int(argv[3]) if len(argv) > 3 else 42
    output.write_text(synthetic_csv_text(n=n, seed=seed), encoding="utf-8")
    print(f"wrote SYNTHETIC demo data ({n} rows, seed {seed}) to {output}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main(sys.argv))
