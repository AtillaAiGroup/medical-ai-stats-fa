# medical-ai-stats-fa

![Demo evaluation on labelled synthetic data: ROC, calibration and decision curve](docs/assets/results.svg)

![Architecture: auditable pure-stdlib evaluation pipeline](docs/assets/architecture.svg)

**ارزیابی دقیق و قابل‌ممیزی مدل‌های یادگیری ماشین روی داده‌های جدولی پزشکی — فقط با کتابخانهٔ استاندارد پایتون، بدون هیچ وابستگی خارجی.**

**Rigorous, auditable ML evaluation for medical tabular data — pure Python standard library, zero dependencies** (no NumPy, no scikit-learn). Every formula is documented in the docstrings and below, so each number can be checked line by line.

> ⚠️ **Honest scope / دامنهٔ صادقانه:** This is an evaluation-toolkit **demo** by [AtillAI](https://atillai.ir), not a medical device and not a substitute for clinical validation. All demo data in this repository is **synthetic** and labelled `SYNTHETIC` inside the file, in the CLI output, in the Markdown report and in the web UI. No clinical claims or clinical metrics are made anywhere in this project.
>
> این پروژه یک **نمونه‌کد نمایشی** از آتیلا (AtillAI) برای ارزیابی مدل است؛ وسیلهٔ پزشکی نیست و جایگزین اعتبارسنجی بالینی نمی‌شود. همهٔ داده‌های نمایشی **مصنوعی** هستند و در فایل، خروجی خط فرمان، گزارش و رابط وب با برچسب `SYNTHETIC` مشخص شده‌اند.

---

## چه چیزی را محاسبه می‌کند؟ / What it computes

| حوزه / Area | شاخص‌ها / Metrics |
|---|---|
| تمایز / Discrimination | ROC AUC (رتبه‌ای، با مدیریت گره‌ها / rank-based, ties handled), Average Precision (PR AUC) |
| آستانه / Threshold | Sensitivity, Specificity, PPV, NPV, Accuracy, Balanced Accuracy, F1, Youden's J + آستانهٔ بهینهٔ یودن |
| کالیبراسیون / Calibration | Brier score, ECE, جدول بازه‌های کالیبراسیون / calibration bins table |
| عدم‌قطعیت / Uncertainty | فاصلهٔ اطمینان ۹۵٪ بوت‌استرپ (seed ثابت، صدکی) برای AUC و حساسیت و ویژگی |
| سود بالینی / Clinical utility | Decision Curve Analysis: سود خالص مدل در برابر «درمان همه» و «درمان هیچ‌کس» |
| زیرگروه / Subgroups | همهٔ شاخص‌های کلیدی به تفکیک ستون زیرگروه (مثلاً مرکز درمانی) |
| مقایسهٔ دو مدل / Two models | آزمون DeLong برای اختلاف AUC دو مدل روی همان بیماران (paired) |
| خروجی / Output | گزارش Markdown با جدول‌ها، یا JSON ساخت‌یافته؛ رابط وب فارسی راست‌چین |

## روش‌ها و فرمول‌ها / Methods & formulas

Notation: `y ∈ {0,1}` true label, `p ∈ [0,1]` predicted probability, predicted positive iff `p ≥ t` at threshold `t`. TP/FP/TN/FN are the usual confusion counts.

**ROC AUC** (Mann–Whitney, average ranks for ties):

```
AUC = (Σ ranks of positives − n_pos(n_pos+1)/2) / (n_pos · n_neg)
    = P(p_pos > p_neg) + ½·P(p_pos = p_neg)
```

**Average precision** (step-wise PR area, tied scores grouped per threshold — the non-interpolated definition):

```
AP = Σ_t (Recall_t − Recall_{t−1}) · Precision_t
```

**Threshold metrics:**

```
Sensitivity = TP/(TP+FN)      Specificity = TN/(TN+FP)
PPV         = TP/(TP+FP)      NPV         = TN/(TN+FN)
Balanced acc. = (Sensitivity + Specificity)/2
F1 = 2TP/(2TP+FP+FN)         Youden's J  = Sensitivity + Specificity − 1
```

Ratios with a zero denominator are reported as `None`/`—` (undefined), never silently as 0. The Youden-optimal threshold maximises J over the distinct observed scores; ties are broken by higher specificity, then lower threshold (deterministic). ⚠️ Choosing a threshold on the evaluation set itself is optimistic — pre-specify it on validation data.

**Calibration:**

```
Brier = mean((p − y)²)
ECE   = Σ_b (n_b/N) · |mean predicted in bin b − observed rate in bin b|
```

with equal-width bins over `[0,1]` (last bin includes exactly 1.0); the full bins table is in every report.

**Bootstrap 95% CIs:** resample cases with replacement (size N, `random.Random(seed)` — exactly reproducible for a given seed), recompute AUC/sensitivity/specificity per resample, report the 2.5th/97.5th percentiles (linear-interpolation quantiles). Single-class resamples are skipped per metric and counted (`n_valid`).

**Decision curve analysis** at threshold probability `pt` (Vickers & Elkin):

```
Net benefit (model)      = TP/N − (FP/N) · pt/(1−pt)
Net benefit (treat all)  = prevalence − (1−prevalence) · pt/(1−pt)
Net benefit (treat none) = 0
```

**DeLong test** (DeLong, DeLong & Clarke-Pearson, 1988): with `ψ(a,b) = 1, ½, 0` for `a >, =, < b`, structural components `V10(i) = mean_j ψ(p_pos_i, p_neg_j)` and `V01(j) = mean_i ψ(p_pos_i, p_neg_j)` per model, `Cov(AUC) = S10/n_pos + S01/n_neg` from the sample covariances of the components, `z = (AUC₁−AUC₂)/√Var(AUC₁−AUC₂)`, two-sided p from the normal CDF (via `math.erf`). Complexity is O(n_pos·n_neg) per model — fine for evaluation sets, not for millions of rows.

**Subgroups:** per-group N, prevalence, AUC (`None` if a group has a single class), sensitivity/specificity/PPV/NPV at the operating threshold, and Brier score.

## نصب / Install

Python ≥ 3.10. No runtime dependencies.

```bash
git clone <this-repo>
cd medical-ai-stats-fa
pip install -e .          # provides the `atillai-medstats` command
# …or run without installing:
PYTHONPATH=src python -m medical_ai_stats_fa.cli demo
```

## استفاده / Usage

### ۱) دمو با دادهٔ مصنوعی / Demo on labelled synthetic data

```bash
atillai-medstats demo                                  # Markdown report
atillai-medstats demo --format json --bootstrap 2000
atillai-medstats demo --csv synthetic.csv --output report.md
```

The synthetic generator (seeded, deterministic): labels ~ Bernoulli(0.30); scores ~ Beta(5,2) for positives and Beta(2,5) for negatives, with a small shift for `site-B`, plus a slightly weaker second model for the DeLong demo. These scores are **not calibrated probabilities** — the ECE in the demo report shows exactly that, which is the teaching point.

### ۲) ارزیابی دادهٔ خودتان / Evaluate your own CSV

CSV with a header row: `y_true` (0/1) and `y_score` (probability in [0,1]); optional subgroup column and second-model column. Lines starting with `#` are comments.

```bash
atillai-medstats evaluate data.csv \
  --threshold 0.5 --bootstrap 1000 --seed 42 \
  --subgroup subgroup --score2-col y_score_2 \
  --format md --output report.md
```

### ۳) رابط وب فارسی / Persian RTL web UI

```bash
atillai-medstats serve --port 8000   # then open http://127.0.0.1:8000
```

White/orange, right-to-left Persian UI on the stdlib `http.server`: paste CSV text or pick a file, set the threshold and subgroup column, read the metrics/calibration/decision-curve/subgroup tables. A «دادهٔ مصنوعی نمایشی» link loads the labelled synthetic set. Local demo server only — no authentication, do not expose it to an untrusted network.

### ۴) به‌صورت کتابخانه / As a library

```python
from medical_ai_stats_fa import roc_auc, bootstrap_metrics, delong_test

y_true  = [1, 1, 0, 0]
y_score = [0.9, 0.4, 0.6, 0.1]
print(roc_auc(y_true, y_score))                      # 0.75
print(bootstrap_metrics(y_true, y_score, n_bootstrap=1000, seed=42)["roc_auc"])
```

## نمونهٔ خروجی (دادهٔ مصنوعی) / Example output (SYNTHETIC data)

Excerpt of `atillai-medstats demo` (N=240, seed=42 — synthetic, not patients):

```markdown
> **SYNTHETIC DEMO DATA** — generated for demonstration only; not patients
> and not clinical evidence.

| ROC AUC | 0.9380 |
| Average precision (PR AUC) | 0.9224 |
| Brier score | 0.1183 |
| Expected calibration error (ECE) | 0.1488 |

| roc_auc     | 0.9380 | [0.9047, 0.9655] | 1000/1000 (seed 42) |
| sensitivity | 0.8571 | [0.7831, 0.9248] | 1000/1000 (seed 42) |
| specificity | 0.8859 | [0.8322, 0.9346] | 1000/1000 (seed 42) |

DeLong: AUC₁=0.9380, AUC₂=0.8879, difference=0.0501,
95% CI [0.0009, 0.0992], z=1.996, p=0.0459
```

Note the deliberately honest pattern: strong discrimination (AUC) alongside poor calibration (ECE ≈ 0.15), because the synthetic scores were never calibrated. AUC alone does not make a medical model usable — that is why this toolkit reports calibration, decision curves and subgroup metrics next to it.

## محدودیت‌ها / Limitations

- Binary outcomes only; scores must be probabilities in [0,1] for calibration/Brier/decision-curve metrics.
- Percentile bootstrap (not BCa); DeLong is O(n_pos·n_neg).
- No plotting (tables only), no model training — this evaluates predictions, it does not fit models.
- Not a medical device; no clinical validation is claimed or implied. Real use needs a pre-specified threshold, an external validation cohort, and clinical governance.

## نسخهٔ تولیدی / Production

This repository is a transparent sample of how AtillAI builds and audits medical-AI evaluation code. Production medical-AI and data-science work — model development, rigorous evaluation, Persian-language interfaces — lives at **[https://atillai.ir](https://atillai.ir)**.

این مخزن نمونه‌ای شفاف از شیوهٔ ساخت و ممیزی کد ارزیابی هوش مصنوعی پزشکی در آتیلاست. کار تولیدی هوش مصنوعی پزشکی و علم داده در **[atillai.ir](https://atillai.ir)** انجام می‌شود.

## تست‌ها / Tests

```bash
pip install -e ".[test]"
python -m pytest -q
```

37 tests with hand-computed expected values (AUC perfect/reversed/ties, AP with grouped ties, Brier, ECE, sensitivity/specificity, net benefit vs treat-all/none, bootstrap seed reproducibility, DeLong identical/perfect-vs-reversed/sanity, CSV validation, synthetic labelling, CLI and web rendering). CI runs Python 3.10–3.12.

## ساختار / Layout

```
src/medical_ai_stats_fa/
  metrics.py    ROC/PR AUC, threshold metrics, calibration, DCA, subgroups
  bootstrap.py  seeded percentile bootstrap CIs
  delong.py     DeLong paired-AUC test
  data.py       CSV loading + labelled synthetic generator
  report.py     evaluate_dataset() + Markdown report
  cli.py        atillai-medstats: evaluate | demo | serve
  web.py        Persian RTL UI (stdlib http.server)
tests/          hand-computed tests
examples/       synthetic CSV generator + labelled synthetic_demo.csv
```

## شکل‌ها / Figures

شکل‌های بالای این صفحه از اجرای واقعی دمو روی دادهٔ مصنوعی برچسب‌خورده (`SYNTHETIC`، بذر ۴۲) ساخته شده‌اند و با `python scripts/make_figures.py` (فقط کتابخانهٔ استاندارد) بازتولید می‌شوند.

The figures at the top come from actually running the demo on the labelled SYNTHETIC data (seed 42) and are regenerated by `python scripts/make_figures.py` (stdlib only).

## مجوز / License

MIT — see [LICENSE](LICENSE). © 2026 AtillAI (https://atillai.ir).
