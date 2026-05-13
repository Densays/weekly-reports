#!/usr/bin/env python3
"""Анализ расхода Anthropic API за период (по умолчанию 14 дней).

Источники данных:
  --csv FILE     CSV-экспорт из Anthropic Console (Settings -> Usage -> Export)
  --admin-api    Запрос к Admin API (требуется env ANTHROPIC_ADMIN_KEY)

Примеры:
  python scripts/analyze_usage.py --csv usage_export.csv
  python scripts/analyze_usage.py --csv usage.csv --days 7 --end 2026-05-13
  ANTHROPIC_ADMIN_KEY=sk-ant-admin... python scripts/analyze_usage.py --admin-api

Вывод:
  - Сводка в консоль (по дням и моделям)
  - HTML-отчёт (по умолчанию usage_report.html)
"""

import argparse
import csv
import json
import os
import sys
import urllib.error
import urllib.parse
import urllib.request
from collections import defaultdict
from datetime import datetime, timedelta, timezone
from pathlib import Path


def parse_args():
    p = argparse.ArgumentParser(
        description=__doc__,
        formatter_class=argparse.RawDescriptionHelpFormatter,
    )
    src = p.add_mutually_exclusive_group(required=True)
    src.add_argument("--csv", help="Путь к CSV-экспорту из Console")
    src.add_argument(
        "--admin-api",
        action="store_true",
        help="Использовать Admin API (env ANTHROPIC_ADMIN_KEY)",
    )
    p.add_argument("--days", type=int, default=14, help="Период в днях (по умолчанию 14)")
    p.add_argument(
        "--end",
        default=None,
        help="Последний день периода YYYY-MM-DD UTC (по умолчанию сегодня)",
    )
    p.add_argument("--out", default="usage_report.html", help="Путь к HTML-отчёту")
    return p.parse_args()


def period(days, end_iso):
    if end_iso:
        end_inclusive = datetime.fromisoformat(end_iso).replace(tzinfo=timezone.utc)
    else:
        end_inclusive = datetime.now(timezone.utc).replace(
            hour=0, minute=0, second=0, microsecond=0
        )
    end_exclusive = end_inclusive + timedelta(days=1)
    start = end_exclusive - timedelta(days=days)
    return start, end_exclusive


# ---------------- CSV ----------------

CSV_FIELD_ALIASES = {
    "date": ["date", "day", "timestamp", "starting_at", "bucket", "period"],
    "model": ["model", "model_id"],
    "input_tokens": ["input_tokens", "uncached_input_tokens", "input"],
    "output_tokens": ["output_tokens", "output"],
    "cache_creation_tokens": [
        "cache_creation_input_tokens",
        "cache_write_tokens",
        "cache_creation_tokens",
    ],
    "cache_read_tokens": ["cache_read_input_tokens", "cache_read_tokens"],
    "cost": ["cost", "cost_usd", "amount", "total_cost", "amount_usd"],
    "requests": ["requests", "request_count", "calls", "num_requests"],
}


def resolve_columns(fieldnames):
    lower = {f.lower().strip(): f for f in fieldnames}
    mapping = {}
    for canonical, aliases in CSV_FIELD_ALIASES.items():
        for alias in aliases:
            if alias in lower:
                mapping[canonical] = lower[alias]
                break
    return mapping


def parse_date(s):
    s = (s or "").strip()
    if not s:
        return ""
    for fmt in (
        "%Y-%m-%d",
        "%Y-%m-%dT%H:%M:%S%z",
        "%Y-%m-%dT%H:%M:%SZ",
        "%Y-%m-%d %H:%M:%S",
        "%m/%d/%Y",
        "%d.%m.%Y",
    ):
        try:
            cleaned = s.replace("Z", "+0000") if "%z" in fmt else s
            d = datetime.strptime(cleaned, fmt)
            return d.date().isoformat()
        except ValueError:
            continue
    return s[:10]


def num(v):
    if v is None or v == "":
        return 0.0
    try:
        return float(str(v).replace(",", "").replace("$", "").strip())
    except ValueError:
        return 0.0


def load_csv(path, start, end):
    rows = []
    with open(path, newline="", encoding="utf-8-sig") as f:
        reader = csv.DictReader(f)
        if not reader.fieldnames:
            sys.exit(f"CSV {path}: нет заголовка")
        cols = resolve_columns(reader.fieldnames)
        if "date" not in cols:
            sys.exit(
                f"CSV: не найдена колонка с датой. "
                f"Заголовки: {reader.fieldnames}. "
                f"Ожидаются: {CSV_FIELD_ALIASES['date']}"
            )
        start_d = start.date().isoformat()
        end_d = end.date().isoformat()
        for r in reader:
            date = parse_date(r.get(cols["date"], ""))
            if not date or date < start_d or date >= end_d:
                continue
            rows.append(
                {
                    "date": date,
                    "model": (r.get(cols.get("model", ""), "") or "unknown").strip()
                    or "unknown",
                    "input_tokens": int(num(r.get(cols.get("input_tokens", ""), 0))),
                    "output_tokens": int(num(r.get(cols.get("output_tokens", ""), 0))),
                    "cache_creation_tokens": int(
                        num(r.get(cols.get("cache_creation_tokens", ""), 0))
                    ),
                    "cache_read_tokens": int(
                        num(r.get(cols.get("cache_read_tokens", ""), 0))
                    ),
                    "cost": num(r.get(cols.get("cost", ""), 0)),
                    "requests": int(num(r.get(cols.get("requests", ""), 1)) or 1),
                }
            )
    return rows


# ---------------- Admin API ----------------


def admin_get(path, params, key):
    qs = urllib.parse.urlencode(params, doseq=True)
    url = f"https://api.anthropic.com/v1/organizations/{path}?{qs}"
    req = urllib.request.Request(
        url,
        headers={
            "x-api-key": key,
            "anthropic-version": "2023-06-01",
        },
    )
    try:
        with urllib.request.urlopen(req, timeout=30) as resp:
            return json.loads(resp.read())
    except urllib.error.HTTPError as e:
        body = e.read().decode("utf-8", errors="replace")
        sys.exit(f"Admin API HTTP {e.code} ({url}): {body}")
    except urllib.error.URLError as e:
        sys.exit(f"Admin API ошибка сети: {e}")


def iso_z(dt):
    return dt.astimezone(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")


def fetch_admin(start, end):
    key = os.environ.get("ANTHROPIC_ADMIN_KEY")
    if not key:
        sys.exit(
            "ERROR: переменная ANTHROPIC_ADMIN_KEY не задана. "
            "Создайте Admin Key в Console -> Settings -> Admin Keys."
        )

    rows = []

    page = None
    while True:
        params = {
            "starting_at": iso_z(start),
            "ending_at": iso_z(end),
            "bucket_width": "1d",
            "group_by[]": ["model"],
            "limit": 50,
        }
        if page:
            params["page"] = page
        data = admin_get("usage_report/messages", params, key)
        for bucket in data.get("data", []):
            date = (bucket.get("starting_at") or "")[:10]
            for r in bucket.get("results", []):
                rows.append(
                    {
                        "date": date,
                        "model": r.get("model") or "unknown",
                        "input_tokens": int(
                            r.get("uncached_input_tokens")
                            or r.get("input_tokens")
                            or 0
                        ),
                        "output_tokens": int(r.get("output_tokens") or 0),
                        "cache_creation_tokens": int(
                            r.get("cache_creation_input_tokens") or 0
                        ),
                        "cache_read_tokens": int(
                            r.get("cache_read_input_tokens") or 0
                        ),
                        "cost": 0.0,
                        "requests": int(
                            r.get("requests") or r.get("server_tool_use") or 0
                        )
                        or 1,
                    }
                )
        if not data.get("has_more"):
            break
        page = data.get("next_page")
        if not page:
            break

    cost_by_date = defaultdict(float)
    page = None
    while True:
        params = {
            "starting_at": iso_z(start),
            "ending_at": iso_z(end),
            "bucket_width": "1d",
            "limit": 50,
        }
        if page:
            params["page"] = page
        try:
            data = admin_get("cost_report", params, key)
        except SystemExit:
            data = {"data": [], "has_more": False}
        for bucket in data.get("data", []):
            date = (bucket.get("starting_at") or "")[:10]
            for r in bucket.get("results", []):
                amount = r.get("amount")
                if isinstance(amount, dict):
                    cost_by_date[date] += float(amount.get("value") or 0)
                elif amount is not None:
                    cost_by_date[date] += float(amount)
                elif r.get("cost") is not None:
                    cost_by_date[date] += float(r["cost"])
        if not data.get("has_more"):
            break
        page = data.get("next_page")
        if not page:
            break

    daily_totals = defaultdict(int)
    for r in rows:
        daily_totals[r["date"]] += (
            r["input_tokens"]
            + r["output_tokens"]
            + r["cache_creation_tokens"]
            + r["cache_read_tokens"]
        )
    for r in rows:
        total = daily_totals.get(r["date"], 0)
        if total > 0 and r["date"] in cost_by_date:
            r_total = (
                r["input_tokens"]
                + r["output_tokens"]
                + r["cache_creation_tokens"]
                + r["cache_read_tokens"]
            )
            r["cost"] = cost_by_date[r["date"]] * (r_total / total)

    return rows


# ---------------- Analysis ----------------


def aggregate(rows):
    keys = (
        "input_tokens",
        "output_tokens",
        "cache_creation_tokens",
        "cache_read_tokens",
        "cost",
        "requests",
    )
    by_day = defaultdict(lambda: {k: 0.0 for k in keys})
    by_model = defaultdict(lambda: {k: 0.0 for k in keys})
    totals = {k: 0.0 for k in keys}
    for r in rows:
        for k in keys:
            by_day[r["date"]][k] += r[k]
            by_model[r["model"]][k] += r[k]
            totals[k] += r[k]
    return totals, dict(by_day), dict(by_model)


def fmt_n(n):
    return f"{int(n):,}".replace(",", " ")


def fmt_usd(v):
    return f"${v:,.2f}"


def print_summary(start, end, totals, by_day, by_model):
    days = (end - start).days
    end_inclusive = (end - timedelta(days=1)).date()
    total_tokens = (
        totals["input_tokens"]
        + totals["output_tokens"]
        + totals["cache_creation_tokens"]
        + totals["cache_read_tokens"]
    )
    cache_in = totals["cache_read_tokens"]
    total_in = totals["input_tokens"] + totals["cache_creation_tokens"] + cache_in
    cache_ratio = (100 * cache_in / total_in) if total_in > 0 else 0
    active_days = len([d for d in by_day if by_day[d]["requests"] > 0]) or 1

    print()
    print(f"📊 Расход API: {start.date()} — {end_inclusive} ({days} дн.)")
    print("=" * 78)
    print(f"Запросов:               {fmt_n(totals['requests'])}")
    print(f"Input tokens:           {fmt_n(totals['input_tokens'])}")
    print(f"Output tokens:          {fmt_n(totals['output_tokens'])}")
    print(f"Cache creation:         {fmt_n(totals['cache_creation_tokens'])}")
    print(f"Cache read:             {fmt_n(totals['cache_read_tokens'])}")
    print(f"Всего токенов:          {fmt_n(total_tokens)}")
    if total_in > 0:
        print(f"Cache hit ratio:        {cache_ratio:.1f}%")
    if totals["cost"] > 0:
        print(f"Стоимость:              {fmt_usd(totals['cost'])}")
        print(f"Среднее в активный день:{fmt_usd(totals['cost'] / active_days)}")
        print(f"Среднее в день периода: {fmt_usd(totals['cost'] / max(days, 1))}")

    print()
    print("По дням:")
    print(
        f"  {'дата':<12} {'req':>6} {'in':>12} {'out':>12} "
        f"{'cache_w':>12} {'cache_r':>12} {'cost':>10}"
    )
    for date in sorted(by_day.keys()):
        d = by_day[date]
        cost_s = fmt_usd(d["cost"]) if d["cost"] > 0 else "—"
        print(
            f"  {date:<12} {fmt_n(d['requests']):>6} "
            f"{fmt_n(d['input_tokens']):>12} {fmt_n(d['output_tokens']):>12} "
            f"{fmt_n(d['cache_creation_tokens']):>12} "
            f"{fmt_n(d['cache_read_tokens']):>12} {cost_s:>10}"
        )

    print()
    print("По моделям:")
    sorted_models = sorted(
        by_model.items(),
        key=lambda x: -x[1]["cost"]
        if x[1]["cost"] > 0
        else -(x[1]["input_tokens"] + x[1]["output_tokens"]),
    )
    for model, m in sorted_models:
        cost_s = fmt_usd(m["cost"]) if m["cost"] > 0 else "—"
        print(
            f"  {model:<38} req={fmt_n(m['requests']):>6} "
            f"in={fmt_n(m['input_tokens']):>12} out={fmt_n(m['output_tokens']):>12} "
            f"cost={cost_s:>10}"
        )


# ---------------- HTML ----------------

HTML_TPL = """<!DOCTYPE html>
<html lang="ru">
<head>
<meta charset="UTF-8">
<title>Расход API · {start} — {end_inclusive}</title>
<style>
* {{ margin: 0; padding: 0; box-sizing: border-box; }}
body {{
  font-family: -apple-system, BlinkMacSystemFont, 'Segoe UI', Roboto, sans-serif;
  background: linear-gradient(135deg, #667eea 0%, #764ba2 100%);
  min-height: 100vh; padding: 20px; color: #333;
}}
.container {{
  background: white; border-radius: 20px; box-shadow: 0 20px 60px rgba(0,0,0,0.3);
  max-width: 1100px; margin: 0 auto; padding: 40px;
}}
h1 {{ color: #333; font-size: 26px; margin-bottom: 6px; }}
.period {{ color: #888; margin-bottom: 24px; font-size: 14px; }}
.kpi-grid {{
  display: grid; grid-template-columns: repeat(auto-fit, minmax(170px, 1fr));
  gap: 14px; margin-bottom: 30px;
}}
.kpi {{
  background: #f8f9ff; border-left: 4px solid #667eea;
  padding: 16px; border-radius: 10px;
}}
.kpi .label {{ font-size: 11px; color: #888; text-transform: uppercase; letter-spacing: 0.5px; }}
.kpi .value {{ font-size: 22px; font-weight: 600; color: #333; margin-top: 4px; }}
h2 {{ color: #667eea; font-size: 18px; margin: 28px 0 12px 0; }}
table {{ width: 100%; border-collapse: collapse; font-size: 14px; }}
th, td {{ padding: 10px 12px; text-align: right; border-bottom: 1px solid #eef; }}
th {{ background: #f8f9ff; color: #667eea; font-weight: 600; font-size: 12px;
     text-transform: uppercase; letter-spacing: 0.4px; }}
th:first-child, td:first-child {{ text-align: left; }}
tbody tr:hover {{ background: #fafbff; }}
.bar {{ display: inline-block; height: 8px;
       background: linear-gradient(90deg, #667eea, #764ba2);
       border-radius: 4px; vertical-align: middle; margin-left: 6px; }}
.muted {{ color: #aaa; }}
.footer {{ margin-top: 30px; font-size: 12px; color: #888; text-align: center; }}
</style>
</head>
<body>
<div class="container">
  <h1>📊 Расход Anthropic API</h1>
  <div class="period">{start} — {end_inclusive} · {days} дн. · сгенерировано {generated}</div>

  <div class="kpi-grid">
    {kpis}
  </div>

  <h2>По дням</h2>
  <table>
    <thead><tr>
      <th>Дата</th><th>Запросы</th><th>Input</th><th>Output</th>
      <th>Cache write</th><th>Cache read</th><th>Стоимость</th>
    </tr></thead>
    <tbody>
{days_rows}
    </tbody>
  </table>

  <h2>По моделям</h2>
  <table>
    <thead><tr>
      <th>Модель</th><th>Запросы</th><th>Input</th><th>Output</th>
      <th>Cache write</th><th>Cache read</th><th>Стоимость</th>
    </tr></thead>
    <tbody>
{models_rows}
    </tbody>
  </table>

  <div class="footer">scripts/analyze_usage.py</div>
</div>
</body>
</html>
"""


def render_html(start, end, totals, by_day, by_model, out_path):
    days = (end - start).days
    end_inclusive = (end - timedelta(days=1)).date()
    total_tokens = (
        totals["input_tokens"]
        + totals["output_tokens"]
        + totals["cache_creation_tokens"]
        + totals["cache_read_tokens"]
    )
    cache_in = totals["cache_read_tokens"]
    total_in = totals["input_tokens"] + totals["cache_creation_tokens"] + cache_in
    cache_ratio = (100 * cache_in / total_in) if total_in > 0 else 0
    active_days = len([d for d in by_day if by_day[d]["requests"] > 0]) or 1

    kpis = []

    def kpi(label, value):
        kpis.append(
            f'<div class="kpi"><div class="label">{label}</div>'
            f'<div class="value">{value}</div></div>'
        )

    kpi("Запросов", fmt_n(totals["requests"]))
    kpi("Всего токенов", fmt_n(total_tokens))
    kpi("Input", fmt_n(totals["input_tokens"]))
    kpi("Output", fmt_n(totals["output_tokens"]))
    kpi("Cache write", fmt_n(totals["cache_creation_tokens"]))
    kpi("Cache read", fmt_n(totals["cache_read_tokens"]))
    if total_in > 0:
        kpi("Cache hit", f"{cache_ratio:.1f}%")
    if totals["cost"] > 0:
        kpi("Стоимость", fmt_usd(totals["cost"]))
        kpi("Средн./день", fmt_usd(totals["cost"] / max(days, 1)))
        kpi("Средн./активный день", fmt_usd(totals["cost"] / active_days))

    max_cost = max((d.get("cost", 0) for d in by_day.values()), default=0)
    days_rows = []
    for date in sorted(by_day.keys()):
        d = by_day[date]
        cost_str = fmt_usd(d["cost"]) if d["cost"] > 0 else '<span class="muted">—</span>'
        bar = ""
        if max_cost > 0 and d["cost"] > 0:
            w = int(80 * d["cost"] / max_cost)
            bar = f'<span class="bar" style="width:{w}px"></span>'
        days_rows.append(
            f"      <tr><td>{date}</td><td>{fmt_n(d['requests'])}</td>"
            f"<td>{fmt_n(d['input_tokens'])}</td><td>{fmt_n(d['output_tokens'])}</td>"
            f"<td>{fmt_n(d['cache_creation_tokens'])}</td>"
            f"<td>{fmt_n(d['cache_read_tokens'])}</td>"
            f"<td>{cost_str}{bar}</td></tr>"
        )

    models_rows = []
    sorted_models = sorted(
        by_model.items(),
        key=lambda x: -x[1]["cost"]
        if x[1]["cost"] > 0
        else -(x[1]["input_tokens"] + x[1]["output_tokens"]),
    )
    for model, m in sorted_models:
        cost_str = fmt_usd(m["cost"]) if m["cost"] > 0 else '<span class="muted">—</span>'
        models_rows.append(
            f"      <tr><td>{model}</td><td>{fmt_n(m['requests'])}</td>"
            f"<td>{fmt_n(m['input_tokens'])}</td><td>{fmt_n(m['output_tokens'])}</td>"
            f"<td>{fmt_n(m['cache_creation_tokens'])}</td>"
            f"<td>{fmt_n(m['cache_read_tokens'])}</td>"
            f"<td>{cost_str}</td></tr>"
        )

    html = HTML_TPL.format(
        start=start.date().isoformat(),
        end_inclusive=end_inclusive.isoformat(),
        days=days,
        generated=datetime.now(timezone.utc).strftime("%Y-%m-%d %H:%M UTC"),
        kpis="\n    ".join(kpis),
        days_rows="\n".join(days_rows)
        or '      <tr><td colspan="7" class="muted">Нет данных</td></tr>',
        models_rows="\n".join(models_rows)
        or '      <tr><td colspan="7" class="muted">Нет данных</td></tr>',
    )
    Path(out_path).write_text(html, encoding="utf-8")


def main():
    args = parse_args()
    start, end = period(args.days, args.end)

    if args.csv:
        rows = load_csv(args.csv, start, end)
    else:
        rows = fetch_admin(start, end)

    end_inclusive = (end - timedelta(days=1)).date()
    if not rows:
        print(f"⚠ Нет данных за период {start.date()} — {end_inclusive}")
        sys.exit(1)

    totals, by_day, by_model = aggregate(rows)
    print_summary(start, end, totals, by_day, by_model)
    render_html(start, end, totals, by_day, by_model, args.out)
    print(f"\n✅ HTML-отчёт: {args.out}")


if __name__ == "__main__":
    main()
