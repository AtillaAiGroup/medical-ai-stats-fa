#!/usr/bin/env python3
"""Regenerate docs/assets/{results,architecture}.svg from a real demo run.

Stdlib only, like the package itself. All numbers come from evaluating the
labelled SYNTHETIC demo dataset (``synthetic_dataset(n=240, seed=42)``,
bootstrap 1000, seed 42 — the CLI ``demo`` defaults) at generation time.
Synthetic data: no clinical claim is made anywhere in these figures.
Run from the repository root:

    python scripts/make_figures.py
"""

from __future__ import annotations

import html
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from medical_ai_stats_fa.data import synthetic_dataset  # noqa: E402
from medical_ai_stats_fa.report import evaluate_dataset  # noqa: E402

# Clinical-journal palette: white ground, navy ink, teal + coral accents.
BG, INK, MUTED = "#FFFFFF", "#12355B", "#5C6B7A"
TEAL, CORAL, GRID, PALE = "#0E7C86", "#E4572E", "#DCE5EC", "#EEF4F7"
SANS = "Helvetica, Arial, sans-serif"
MONO = "'DejaVu Sans Mono', Consolas, monospace"
W, H = 1240, 800


def esc(text: object) -> str:
    return html.escape(str(text), quote=True)


def text(x, y, s, size=15, fill=INK, font=SANS, weight=400, anchor="start",
         spacing=None):
    ls = f' letter-spacing="{spacing}"' if spacing else ""
    return (f'<text x="{x:.1f}" y="{y:.1f}" font-family="{font}" '
            f'font-size="{size}" font-weight="{weight}" fill="{fill}" '
            f'text-anchor="{anchor}"{ls}>{esc(s)}</text>')


def panel(out, x, y, w, h, title, xlabel, ylabel,
          xticks, yticks, xlim, ylim):
    """Draw a framed panel with gridlines; return data->pixel mappers."""
    out.append(f'<rect x="{x}" y="{y}" width="{w}" height="{h}" '
               f'fill="{PALE}" stroke="{GRID}"/>')
    out.append(text(x, y - 14, title, 15, INK, SANS, 700, spacing=1.2))

    def px(v):
        return x + (v - xlim[0]) / (xlim[1] - xlim[0]) * w

    def py(v):
        return y + h - (v - ylim[0]) / (ylim[1] - ylim[0]) * h

    for t in xticks:
        out.append(f'<line x1="{px(t):.1f}" y1="{y}" x2="{px(t):.1f}" '
                   f'y2="{y+h}" stroke="{GRID}"/>')
        out.append(text(px(t), y + h + 22, f"{t:g}", 12.5, MUTED, MONO,
                        anchor="middle"))
    for t in yticks:
        out.append(f'<line x1="{x}" y1="{py(t):.1f}" x2="{x+w}" '
                   f'y2="{py(t):.1f}" stroke="{GRID}"/>')
        out.append(text(x - 9, py(t) + 4, f"{t:g}", 12.5, MUTED, MONO,
                        anchor="end"))
    out.append(text(x + w / 2, y + h + 48, xlabel, 13.5, MUTED,
                    anchor="middle"))
    out.append(f'<text x="{x-44}" y="{y+h/2:.1f}" font-family="{SANS}" '
               f'font-size="13.5" fill="{MUTED}" text-anchor="middle" '
               f'transform="rotate(-90 {x-44} {y+h/2:.1f})">'
               f'{esc(ylabel)}</text>')
    return px, py


def polyline(points, colour, width=2.5, dash=None):
    pts = " ".join(f"{a:.1f},{b:.1f}" for a, b in points)
    d = f' stroke-dasharray="{dash}"' if dash else ""
    return (f'<polyline points="{pts}" fill="none" stroke="{colour}" '
            f'stroke-width="{width}" stroke-linejoin="round"{d}/>')


def roc_points(y_true, y_score):
    """Empirical ROC vertices sweeping every distinct observed score."""
    pos, neg = sum(y_true), len(y_true) - sum(y_true)
    points = [(0.0, 0.0)]
    for t in sorted(set(y_score), reverse=True):
        tp = sum(1 for y, s in zip(y_true, y_score) if s >= t and y == 1)
        fp = sum(1 for y, s in zip(y_true, y_score) if s >= t and y == 0)
        points.append((fp / neg, tp / pos))
    if points[-1] != (1.0, 1.0):
        points.append((1.0, 1.0))
    return points


def results_svg() -> str:
    ds = synthetic_dataset(n=240, seed=42)
    r = evaluate_dataset(ds, threshold=0.5, n_bootstrap=1000, seed=42)
    assert r["synthetic"]
    boot = r["bootstrap"]["roc_auc"]
    tm, yd = r["threshold_metrics"], r["youden"]

    out = [f'<svg xmlns="http://www.w3.org/2000/svg" width="{W}" height="{H}" '
           f'viewBox="0 0 {W} {H}" role="img">',
           "<title>Medical ML evaluation on synthetic demo data: ROC, "
           "calibration and decision curve</title>",
           f'<rect width="{W}" height="{H}" fill="{BG}"/>',
           f'<rect width="{W}" height="10" fill="{INK}"/>',
           text(64, 66, "MEDICAL-AI-STATS-FA · DEMO EVALUATION", 14, TEAL,
                SANS, 700, spacing=2.5),
           text(64, 118, "Discrimination is not calibration.", 42, INK, SANS,
                700),
           text(64, 150,
                f"SYNTHETIC demo data (n={r['n']}, {r['n_pos']} positive, "
                f"prevalence {r['prevalence']:.1%}, seed 42) — not patients, "
                f"no clinical claim.", 16, MUTED)]
    # SYNTHETIC stamp.
    out.append(f'<rect x="{W-264}" y="44" width="200" height="40" fill="none" '
               f'stroke="{CORAL}" stroke-width="2.5" '
               f'transform="rotate(-3 {W-164} 64)"/>')
    out.append(text(W - 164, 71, "SYNTHETIC", 22, CORAL, SANS, 700,
                    anchor="middle", spacing=4))
    # Headline stat strip.
    stats = [
        ("ROC AUC", f"{r['roc_auc']:.3f}",
         f"95% CI {boot['ci_lower']:.3f}–{boot['ci_upper']:.3f}"),
        ("AVG PRECISION", f"{r['average_precision']:.3f}", "PR area, stepwise"),
        ("BRIER", f"{r['brier_score']:.3f}", "mean (p − y)²"),
        ("ECE", f"{r['ece']:.3f}", "10 calibration bins"),
        ("SENS / SPEC @0.5",
         f"{tm['sensitivity']:.3f} / {tm['specificity']:.3f}",
         f"TP {tm['tp']} · FP {tm['fp']} · TN {tm['tn']} · FN {tm['fn']}"),
    ]
    sx = 64
    for label, value, note in stats:
        out.append(text(sx, 196, label, 12, MUTED, SANS, 700, spacing=1.5))
        out.append(text(sx, 230, value, 30, INK, SANS, 700))
        out.append(text(sx, 254, note, 13, MUTED, MONO))
        sx += 228 if label != "SENS / SPEC @0.5" else 0
    out.append(f'<line x1="64" y1="278" x2="{W-64}" y2="278" stroke="{GRID}" '
               f'stroke-width="1.5"/>')

    py0, ph, pw = 330, 330, 320
    # ---- ROC -------------------------------------------------------------
    px, py = panel(out, 108, py0, pw, ph, "ROC CURVE", "false positive rate",
                   "true positive rate", [0, 0.25, 0.5, 0.75, 1.0],
                   [0, 0.25, 0.5, 0.75, 1.0], (0, 1), (0, 1))
    out.append(polyline([(px(0), py(0)), (px(1), py(1))], MUTED, 1.25, "5 4"))
    out.append(polyline([(px(a), py(b)) for a, b in
                         roc_points(ds.y_true, ds.y_score)], TEAL, 3))
    for fpr, tpr, colour, lab in (
            (1 - tm["specificity"], tm["sensitivity"], CORAL, "t = 0.5"),
            (1 - yd["specificity"], yd["sensitivity"], INK,
             f"Youden t = {yd['threshold']:.3f}")):
        out.append(f'<circle cx="{px(fpr):.1f}" cy="{py(tpr):.1f}" r="6" '
                   f'fill="{colour}" stroke="#fff" stroke-width="2"/>')
        out.append(text(px(fpr) + 12, py(tpr) + 5, lab, 13.5, colour, MONO,
                        700))
    out.append(text(px(0.97), py(0.08), f"AUC {r['roc_auc']:.3f}", 17, TEAL,
                    SANS, 700, anchor="end"))

    # ---- Calibration -----------------------------------------------------
    px, py = panel(out, 500, py0, pw, ph, "CALIBRATION (10 BINS)",
                   "mean predicted probability", "observed event rate",
                   [0, 0.25, 0.5, 0.75, 1.0], [0, 0.25, 0.5, 0.75, 1.0],
                   (0, 1), (0, 1))
    out.append(polyline([(px(0), py(0)), (px(1), py(1))], MUTED, 1.25, "5 4"))
    bins = [b for b in r["calibration_bins"] if b["count"]]
    out.append(polyline([(px(b["mean_predicted"]), py(b["observed_rate"]))
                         for b in bins], CORAL, 2.5))
    for b in bins:
        radius = 4 + (b["count"] ** 0.5) * 1.1
        out.append(f'<circle cx="{px(b["mean_predicted"]):.1f}" '
                   f'cy="{py(b["observed_rate"]):.1f}" r="{radius:.1f}" '
                   f'fill="{CORAL}" fill-opacity="0.75" stroke="#fff" '
                   f'stroke-width="1.5"/>')
    out.append(text(px(0.04), py(0.93),
                    "marker area ∝ bin count", 13, MUTED))
    out.append(text(px(0.04), py(0.86),
                    f"ECE {r['ece']:.3f} — visibly off-diagonal", 13.5,
                    CORAL, SANS, 700))

    # ---- Decision curve --------------------------------------------------
    dc = r["decision_curve"]
    lo = min(min(d["net_benefit_treat_all"] for d in dc), -0.05)
    px, py = panel(out, 892, py0, 284, ph, "DECISION CURVE",
                   "threshold probability", "net benefit",
                   [0.1, 0.2, 0.3, 0.4, 0.5], [-0.2, 0, 0.1, 0.2, 0.3],
                   (0.03, 0.52), (lo - 0.02, 0.38))
    out.append(polyline([(px(d["threshold"]), py(d["net_benefit_treat_all"]))
                         for d in dc], MUTED, 2, "6 4"))
    out.append(polyline([(px(0.03), py(0)), (px(0.52), py(0))], INK, 1.25))
    out.append(polyline([(px(d["threshold"]), py(d["net_benefit_model"]))
                         for d in dc], TEAL, 3))
    out.append(text(px(0.30), py(0.315), "model", 14, TEAL, SANS, 700))
    out.append(text(px(0.30), py(0.045), "treat all", 14, MUTED, SANS, 700))
    out.append(text(px(0.30), py(-0.045), "treat none", 14, INK, SANS, 700))

    out.append(text(64, H - 40,
                    "Source: evaluate_dataset(synthetic_dataset(240, seed=42), "
                    "bootstrap=1000) via scripts/make_figures.py · pure-stdlib "
                    "formulas, each auditable in the docstrings.", 13.5, MUTED))
    out.append("</svg>")
    return "\n".join(out) + "\n"


def architecture_svg() -> str:
    h = 640
    out = [f'<svg xmlns="http://www.w3.org/2000/svg" width="{W}" height="{h}" '
           f'viewBox="0 0 {W} {h}" role="img">',
           "<title>Architecture: auditable evaluation pipeline</title>",
           f'<rect width="{W}" height="{h}" fill="{BG}"/>',
           f'<rect width="{W}" height="10" fill="{INK}"/>',
           text(64, 66, "MEDICAL-AI-STATS-FA · ARCHITECTURE", 14, TEAL, SANS,
                700, spacing=2.5),
           text(64, 118, "Every number, checkable line by line.", 42, INK,
                SANS, 700),
           text(64, 150, "Pure Python standard library — no NumPy, no "
                          "scikit-learn. Formulas live in the docstrings.",
                16, MUTED)]

    def box(x, y, w, bh, title, lines, accent=TEAL, mono_title=False):
        out.append(f'<rect x="{x}" y="{y}" width="{w}" height="{bh}" '
                   f'fill="{PALE}" stroke="{INK}" stroke-width="1.25"/>')
        out.append(f'<rect x="{x}" y="{y}" width="7" height="{bh}" '
                   f'fill="{accent}"/>')
        out.append(text(x + 22, y + 31, title, 17, INK,
                        MONO if mono_title else SANS, 700))
        for j, line in enumerate(lines):
            out.append(text(x + 22, y + 55 + 20 * j, line, 13.5, MUTED))

    def arrow(x1, y1, x2, y2):
        out.append(f'<line x1="{x1}" y1="{y1}" x2="{x2}" y2="{y2}" '
                   f'stroke="{INK}" stroke-width="1.75"/>')
        out.append(f'<path d="M {x2} {y2} l -9 -4.5 l 0 9 z" fill="{INK}"/>')

    box(64, 196, 252, 128, "CSV in · data.py",
        ["y_true, y_score (+ optional", "subgroup / second model).",
         "Line-numbered parse errors;", "SYNTHETIC label honoured."])
    box(64, 368, 252, 128, "Validate",
        ["Labels ∈ {0,1}, scores ∈ [0,1],", "both classes present —",
         "undefined ratios report as", "None, never silently 0."], CORAL)
    arrow(190, 324, 190, 364)

    branches = [
        ("Discrimination", ["ROC AUC (rank-based, ties", "handled) · average precision"]),
        ("Threshold", ["Sens/spec/PPV/NPV, F1,", "Youden's J + optimal t"]),
        ("Calibration", ["Brier score · ECE ·", "10-bin reliability table"]),
        ("Clinical utility", ["Decision curve vs treat-", "all / treat-none"]),
    ]
    by = 196
    for title, lines in branches:
        box(404, by, 300, 78, title, lines)
        arrow(316, 262, 400, by + 39)
        arrow(704, by + 39, 788, 324)
        by += 92
    out.append(text(404, by + 4, "metrics.py — one function per quantity",
                    13, MUTED, MONO))

    box(792, 196, 384, 128, "Uncertainty · bootstrap.py",
        ["Seeded percentile bootstrap 95% CIs for AUC,",
         "sensitivity, specificity (demo: 1000 resamples,",
         "seed 42 — exactly reproducible)."])
    box(792, 368, 384, 128, "Compare · delong.py  →  report.py",
        ["Paired DeLong test for two models on the same",
         "cases; subgroup tables; Markdown / JSON report",
         "and a Persian RTL web UI (stdlib HTTP)."], CORAL)
    arrow(984, 324, 984, 364)

    out.append(text(64, h - 44,
                    "Honest scope: an evaluation-toolkit demo, not a medical "
                    "device and not a substitute for clinical validation. "
                    "All bundled data is synthetic and labelled SYNTHETIC.",
                    14.5, INK))
    out.append("</svg>")
    return "\n".join(out) + "\n"


def main() -> int:
    assets = ROOT / "docs" / "assets"
    assets.mkdir(parents=True, exist_ok=True)
    (assets / "results.svg").write_text(results_svg(), encoding="utf-8")
    (assets / "architecture.svg").write_text(architecture_svg(),
                                            encoding="utf-8")
    ds = synthetic_dataset(n=240, seed=42)
    r = evaluate_dataset(ds, threshold=0.5, n_bootstrap=0, seed=42)
    print(f"wrote {assets}/results.svg and architecture.svg")
    print(f"n={r['n']} auc={r['roc_auc']:.4f} ap="
          f"{r['average_precision']:.4f} brier={r['brier_score']:.4f} "
          f"ece={r['ece']:.4f}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
