"""Minimal Persian RTL web UI on the standard-library HTTP server.

White/orange AtillAI theme, no external assets, no JavaScript framework:
paste CSV text (or pick a file — a few lines of inline JS copy it into the
textarea, so no multipart parsing is needed), submit, and read the metrics
tables. All user input is HTML-escaped before rendering.

This is a local demo server. Do not expose it to a network you do not trust;
it has no authentication and is not hardened for production.
"""

from __future__ import annotations

import html
import urllib.parse
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from typing import Optional

from .data import parse_csv_text, synthetic_csv_text
from .report import evaluate_dataset

__all__ = ["render_page", "serve"]

_MAX_BODY = 2_000_000  # bytes; generous for a pasted evaluation CSV

_STYLE = """
:root{--orange:#f97316;--orange-dark:#ea580c;--ink:#1f2937;--muted:#6b7280;
--line:#fed7aa;--bg:#fff7ed}
*{box-sizing:border-box}
body{margin:0;font-family:Tahoma,'Segoe UI',sans-serif;background:var(--bg);
color:var(--ink);line-height:1.9}
header{background:linear-gradient(135deg,var(--orange),var(--orange-dark));
color:#fff;padding:1.4rem 1rem;text-align:center}
header h1{margin:0;font-size:1.5rem}
header p{margin:.2rem 0 0;opacity:.92;font-size:.92rem}
main{max-width:920px;margin:1.2rem auto;padding:0 1rem 2.5rem}
.card{background:#fff;border:1px solid var(--line);border-radius:14px;
padding:1.1rem 1.2rem;margin-bottom:1.1rem;box-shadow:0 2px 10px rgba(249,115,22,.08)}
label{display:block;font-weight:bold;margin:.7rem 0 .25rem}
textarea{width:100%;min-height:150px;direction:ltr;text-align:left;
font-family:ui-monospace,Consolas,monospace;font-size:.85rem;padding:.6rem;
border:1px solid var(--line);border-radius:10px}
input[type=number],input[type=text]{padding:.45rem .6rem;border:1px solid var(--line);
border-radius:8px;direction:ltr;text-align:left}
.row{display:flex;gap:1rem;flex-wrap:wrap}
.row>div{flex:1;min-width:160px}
button{background:var(--orange);color:#fff;border:0;border-radius:10px;
padding:.65rem 1.6rem;font-size:1rem;cursor:pointer;margin-top:1rem}
button:hover{background:var(--orange-dark)}
table{width:100%;border-collapse:collapse;margin:.6rem 0;font-size:.94rem}
th,td{border:1px solid var(--line);padding:.4rem .6rem;text-align:center}
th{background:#ffedd5}
td:first-child,th:first-child{text-align:right}
.err{background:#fef2f2;border:1px solid #fecaca;color:#991b1b;border-radius:10px;
padding:.7rem 1rem}
.note{color:var(--muted);font-size:.88rem}
a{color:var(--orange-dark)}
code{direction:ltr;unicode-bidi:embed;background:#ffedd5;padding:0 .3rem;border-radius:5px}
"""


def _fmt(value: Optional[float], digits: int = 4) -> str:
    return "—" if value is None else f"{value:.{digits}f}"


def _result_html(result: dict) -> str:
    m = result["threshold_metrics"]
    rows = [
        ("ROC AUC", _fmt(result["roc_auc"])),
        ("Average precision (PR AUC)", _fmt(result["average_precision"])),
        ("Brier score", _fmt(result["brier_score"])),
        ("ECE (خطای کالیبراسیون)", _fmt(result["ece"])),
        ("حساسیت (Sensitivity)", _fmt(m["sensitivity"])),
        ("ویژگی (Specificity)", _fmt(m["specificity"])),
        ("PPV", _fmt(m["ppv"])),
        ("NPV", _fmt(m["npv"])),
        ("دقت متوازن (Balanced accuracy)", _fmt(m["balanced_accuracy"])),
        ("F1", _fmt(m["f1"])),
    ]
    body = "".join(
        f"<tr><td>{html.escape(name)}</td><td dir='ltr'>{value}</td></tr>"
        for name, value in rows
    )
    yd = result["youden"]
    synthetic = (
        "<p class='err'><strong>دادهٔ مصنوعی (SYNTHETIC):</strong> "
        "فقط برای نمایش است؛ بیمار واقعی یا شواهد بالینی نیست.</p>"
        if result.get("synthetic")
        else ""
    )
    calib = "".join(
        "<tr>"
        f"<td dir='ltr'>[{b['bin_lower']:.2f}, {b['bin_upper']:.2f})</td>"
        f"<td>{b['count']}</td>"
        f"<td dir='ltr'>{_fmt(b['mean_predicted'])}</td>"
        f"<td dir='ltr'>{_fmt(b['observed_rate'])}</td></tr>"
        for b in result["calibration_bins"]
    )
    dca = "".join(
        "<tr>"
        f"<td dir='ltr'>{r['threshold']:.2f}</td>"
        f"<td dir='ltr'>{_fmt(r['net_benefit_model'])}</td>"
        f"<td dir='ltr'>{_fmt(r['net_benefit_treat_all'])}</td>"
        f"<td dir='ltr'>{_fmt(r['net_benefit_treat_none'])}</td></tr>"
        for r in result["decision_curve"]
    )
    subgroups_html = ""
    if result.get("subgroups"):
        srows = "".join(
            "<tr>"
            f"<td>{html.escape(str(name))}</td><td>{g['n']}</td>"
            f"<td dir='ltr'>{_fmt(g['roc_auc'])}</td>"
            f"<td dir='ltr'>{_fmt(g['sensitivity'])}</td>"
            f"<td dir='ltr'>{_fmt(g['specificity'])}</td>"
            f"<td dir='ltr'>{_fmt(g['brier'])}</td></tr>"
            for name, g in result["subgroups"].items()
        )
        subgroups_html = (
            "<h3>زیرگروه‌ها</h3><table><tr><th>زیرگروه</th><th>N</th>"
            "<th>ROC AUC</th><th>حساسیت</th><th>ویژگی</th><th>Brier</th></tr>"
            f"{srows}</table>"
        )
    return f"""
<section class="card">
<h2>نتایج ارزیابی</h2>
{synthetic}
<p>N = {result['n']} &nbsp;|&nbsp; مثبت = {result['n_pos']} &nbsp;|&nbsp;
شیوع = <span dir="ltr">{_fmt(result['prevalence'])}</span> &nbsp;|&nbsp;
آستانه = <span dir="ltr">{_fmt(result['threshold'], 3)}</span>
(TP={m['tp']}، FP={m['fp']}، TN={m['tn']}، FN={m['fn']})</p>
<table><tr><th>شاخص</th><th>مقدار</th></tr>{body}</table>
<p>آستانهٔ بهینهٔ یودن روی همین داده:
<strong dir="ltr">{_fmt(yd['threshold'], 3)}</strong>
(J = <span dir="ltr">{_fmt(yd['youden_j'])}</span>) —
انتخاب آستانه روی دادهٔ ارزیابی خوش‌بینانه است؛ برای کاربرد بالینی آن را
از پیش روی دادهٔ اعتبارسنجی تعیین کنید.</p>
<h3>کالیبراسیون</h3>
<table><tr><th>بازه</th><th>تعداد</th><th>میانگین پیش‌بینی</th>
<th>نرخ مشاهده‌شده</th></tr>{calib}</table>
<h3>تحلیل منحنی تصمیم (سود خالص)</h3>
<table><tr><th>آستانهٔ احتمال</th><th>مدل</th><th>درمان همه</th>
<th>درمان هیچ‌کس</th></tr>{dca}</table>
{subgroups_html}
</section>
"""


def render_page(
    csv_text: str = "",
    threshold: str = "0.5",
    subgroup_col: str = "",
    result: Optional[dict] = None,
    error: Optional[str] = None,
) -> str:
    """Render the full RTL page (form + optional result/error). Pure function."""
    error_html = (
        f"<p class='err'>{html.escape(error)}</p>" if error else ""
    )
    result_html = _result_html(result) if result is not None else ""
    return f"""<!DOCTYPE html>
<html lang="fa" dir="rtl">
<head>
<meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
<title>ارزیابی مدل هوش مصنوعی پزشکی | AtillAI</title>
<style>{_STYLE}</style>
</head>
<body>
<header>
<h1>ارزیابی دقیق مدل‌های هوش مصنوعی پزشکی</h1>
<p>medical-ai-stats-fa — نمونه‌کد متن‌باز آتیلا (AtillAI) ·
<a href="https://atillai.ir" style="color:#fff">atillai.ir</a></p>
</header>
<main>
<section class="card">
<p>دادهٔ ارزیابی را به‌صورت CSV وارد کنید: ستون‌های
<code>y_true</code> (۰/۱) و <code>y_score</code> (احتمال بین ۰ و ۱)،
و در صورت تمایل یک ستون زیرگروه. متن را بچسبانید یا فایل را انتخاب کنید.</p>
{error_html}
<form method="post" action="/evaluate">
<label for="csv">متن CSV</label>
<textarea id="csv" name="csv" placeholder="y_true,y_score,subgroup&#10;1,0.91,site-A&#10;0,0.12,site-B">{html.escape(csv_text)}</textarea>
<label for="file">یا انتخاب فایل CSV</label>
<input type="file" id="file" accept=".csv,text/csv,text/plain">
<div class="row">
<div><label for="threshold">آستانهٔ تصمیم</label>
<input type="number" id="threshold" name="threshold" step="0.01" min="0" max="1"
value="{html.escape(threshold, quote=True)}"></div>
<div><label for="subgroup">نام ستون زیرگروه (اختیاری)</label>
<input type="text" id="subgroup" name="subgroup"
value="{html.escape(subgroup_col, quote=True)}" placeholder="subgroup"></div>
</div>
<button type="submit">ارزیابی کن</button>
<a href="/?demo=1" style="margin-inline-start:1rem">بارگذاری دادهٔ مصنوعی نمایشی</a>
</form>
<p class="note">این ابزار نمایشی است و وسیلهٔ پزشکی نیست؛ جایگزین
اعتبارسنجی بالینی نمی‌شود. دادهٔ نمایشی کاملاً مصنوعی و برچسب‌خورده است.</p>
</section>
{result_html}
</main>
<script>
document.getElementById('file').addEventListener('change', function (e) {{
  var f = e.target.files[0]; if (!f) return;
  var r = new FileReader();
  r.onload = function () {{ document.getElementById('csv').value = r.result; }};
  r.readAsText(f);
}});
</script>
</body>
</html>
"""


class _Handler(BaseHTTPRequestHandler):
    server_version = "medical-ai-stats-fa/0.1"

    def log_message(self, format: str, *args: object) -> None:  # noqa: A002
        pass  # keep the demo console quiet

    def _send_html(self, page: str, status: int = 200) -> None:
        body = page.encode("utf-8")
        self.send_response(status)
        self.send_header("Content-Type", "text/html; charset=utf-8")
        self.send_header("Content-Length", str(len(body)))
        self.end_headers()
        self.wfile.write(body)

    def do_GET(self) -> None:
        parsed = urllib.parse.urlparse(self.path)
        if parsed.path != "/":
            self._send_html(render_page(error="صفحه یافت نشد (404)."), status=404)
            return
        query = urllib.parse.parse_qs(parsed.query)
        if query.get("demo"):
            self._send_html(
                render_page(csv_text=synthetic_csv_text(), subgroup_col="subgroup")
            )
        else:
            self._send_html(render_page())

    def do_POST(self) -> None:
        if urllib.parse.urlparse(self.path).path != "/evaluate":
            self._send_html(render_page(error="صفحه یافت نشد (404)."), status=404)
            return
        try:
            length = int(self.headers.get("Content-Length", "0"))
        except ValueError:
            length = 0
        if length <= 0 or length > _MAX_BODY:
            self._send_html(
                render_page(error="حجم داده نامعتبر یا بیش از حد مجاز است."),
                status=400,
            )
            return
        form = urllib.parse.parse_qs(
            self.rfile.read(length).decode("utf-8", errors="replace")
        )
        csv_text = form.get("csv", [""])[0]
        threshold_raw = form.get("threshold", ["0.5"])[0]
        subgroup_col = form.get("subgroup", [""])[0].strip()
        try:
            threshold = float(threshold_raw)
            if not 0.0 <= threshold <= 1.0:
                raise ValueError("آستانه باید بین ۰ و ۱ باشد.")
            ds = parse_csv_text(
                csv_text, subgroup_col=subgroup_col or None
            )
            result = evaluate_dataset(ds, threshold=threshold)
        except ValueError as exc:
            self._send_html(
                render_page(
                    csv_text=csv_text,
                    threshold=threshold_raw,
                    subgroup_col=subgroup_col,
                    error=f"خطا: {exc}",
                ),
                status=400,
            )
            return
        self._send_html(
            render_page(
                csv_text=csv_text,
                threshold=threshold_raw,
                subgroup_col=subgroup_col,
                result=result,
            )
        )


def serve(host: str = "127.0.0.1", port: int = 8000) -> None:
    """Run the demo web UI until interrupted (Ctrl+C)."""
    server = ThreadingHTTPServer((host, port), _Handler)
    print(f"medical-ai-stats-fa UI: http://{host}:{port}  (Ctrl+C to stop)")
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        pass
    finally:
        server.server_close()
