"""Command-line interface: ``atillai-medstats``.

Subcommands
-----------
* ``evaluate DATA.csv`` — full evaluation report (Markdown or JSON).
* ``demo`` — generate labelled SYNTHETIC data and evaluate it.
* ``serve`` — Persian RTL web UI on the stdlib HTTP server.
"""

from __future__ import annotations

import argparse
import json
import math
import sys
from pathlib import Path
from typing import Optional, Sequence

from .data import load_csv, synthetic_csv_text, synthetic_dataset
from .report import evaluate_dataset, render_markdown
from .web import serve

__all__ = ["main", "build_parser"]


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="atillai-medstats",
        description=(
            "Rigorous ML evaluation for medical tabular data "
            "(pure stdlib). AtillAI sample code — https://atillai.ir"
        ),
    )
    sub = parser.add_subparsers(dest="command", required=True)

    ev = sub.add_parser("evaluate", help="evaluate a CSV with y_true/y_score")
    ev.add_argument("csv", help="path to the CSV file")
    ev.add_argument("--threshold", type=float, default=0.5,
                    help="operating threshold (default 0.5)")
    ev.add_argument("--bootstrap", type=int, default=0, metavar="N",
                    help="bootstrap resamples for 95%% CIs (default 0 = off)")
    ev.add_argument("--seed", type=int, default=42,
                    help="bootstrap seed (default 42)")
    ev.add_argument("--subgroup", metavar="COL", default=None,
                    help="name of the subgroup column")
    ev.add_argument("--score2-col", metavar="COL", default=None,
                    help="second model's score column (enables DeLong test)")
    ev.add_argument("--y-true-col", default="y_true")
    ev.add_argument("--y-score-col", default="y_score")
    ev.add_argument("--format", choices=("md", "json"), default="md")
    ev.add_argument("--output", metavar="PATH", default=None,
                    help="write the report to PATH instead of stdout")

    demo = sub.add_parser(
        "demo", help="evaluate labelled SYNTHETIC demo data (not patients)"
    )
    demo.add_argument("--n", type=int, default=240, help="synthetic cases")
    demo.add_argument("--seed", type=int, default=42)
    demo.add_argument("--threshold", type=float, default=0.5)
    demo.add_argument("--bootstrap", type=int, default=1000, metavar="N")
    demo.add_argument("--format", choices=("md", "json"), default="md")
    demo.add_argument("--output", metavar="PATH", default=None,
                      help="write the report to PATH instead of stdout")
    demo.add_argument("--csv", metavar="PATH", default=None,
                      help="also write the synthetic CSV to PATH")

    srv = sub.add_parser("serve", help="run the Persian RTL web UI locally")
    srv.add_argument("--host", default="127.0.0.1")
    srv.add_argument("--port", type=int, default=8000)
    return parser


def _json_safe(value: object) -> object:
    """Replace non-finite floats (e.g. a degenerate DeLong z=inf) with strings
    so the output is always strict, valid JSON."""
    if isinstance(value, float) and not math.isfinite(value):
        return str(value)
    if isinstance(value, dict):
        return {k: _json_safe(v) for k, v in value.items()}
    if isinstance(value, (list, tuple)):
        return [_json_safe(v) for v in value]
    return value


def _emit(result: dict, fmt: str, output: Optional[str], title: str) -> None:
    if fmt == "json":
        text = json.dumps(
            _json_safe(result), indent=2, ensure_ascii=False, allow_nan=False
        )
    else:
        text = render_markdown(result, title=title)
    if output:
        Path(output).write_text(text + "\n", encoding="utf-8")
        print(f"wrote {output}")
    else:
        print(text)


def main(argv: Optional[Sequence[str]] = None) -> int:
    args = build_parser().parse_args(argv)
    try:
        if args.command == "serve":
            serve(host=args.host, port=args.port)
            return 0
        if args.command == "evaluate":
            ds = load_csv(
                args.csv,
                y_true_col=args.y_true_col,
                y_score_col=args.y_score_col,
                subgroup_col=args.subgroup,
                score2_col=args.score2_col,
            )
            result = evaluate_dataset(
                ds,
                threshold=args.threshold,
                n_bootstrap=args.bootstrap,
                seed=args.seed,
            )
            _emit(result, args.format, args.output,
                  title="Medical ML evaluation report")
            return 0
        if args.command == "demo":
            if args.csv:
                Path(args.csv).write_text(
                    synthetic_csv_text(n=args.n, seed=args.seed),
                    encoding="utf-8",
                )
                print(f"wrote SYNTHETIC demo CSV to {args.csv}", file=sys.stderr)
            ds = synthetic_dataset(n=args.n, seed=args.seed)
            result = evaluate_dataset(
                ds,
                threshold=args.threshold,
                n_bootstrap=args.bootstrap,
                seed=args.seed,
            )
            _emit(result, args.format, args.output,
                  title="Medical ML evaluation report (SYNTHETIC demo)")
            return 0
    except (ValueError, OSError) as exc:
        print(f"error: {exc}", file=sys.stderr)
        return 2
    return 2  # unreachable: argparse enforces a subcommand


if __name__ == "__main__":
    raise SystemExit(main())
