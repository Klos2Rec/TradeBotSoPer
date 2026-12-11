"""Self-contained HTML report generator for GitHub Pages (docs/index.html)."""
from __future__ import annotations

import html
import os
from datetime import date, datetime
from typing import Any, Iterable, Optional
from urllib.parse import quote

import pandas as pd

from .models import Signal
from .notify import CRITERIA_LABEL, STATUS_LABEL, TF_LABEL, fmt_num, index_label, yahoo_url
from .state import history_since

DEFAULT_OUTPUT_DIR = "docs"
DEFAULT_HISTORY_DAYS = 30

CSS = """
:root {
  --bg: #131722; --card: #1c212e; --card2: #181c28; --border: #2a2e39;
  --text: #d1d4dc; --muted: #8a8f9c; --up: #26a69a; --down: #ef5350; --accent: #42a5f5; --warn: #ffb74d;
}
* { box-sizing: border-box; }
body { margin: 0; font-family: -apple-system, BlinkMacSystemFont, "Segoe UI", Roboto, sans-serif;
       background: var(--bg); color: var(--text); line-height: 1.45; }
a { color: var(--accent); text-decoration: none; }
a:hover { text-decoration: underline; }
.wrap { max-width: 1320px; margin: 0 auto; padding: 24px 18px 48px; }
header { display: flex; flex-wrap: wrap; justify-content: space-between; align-items: center;
         gap: 12px; border-bottom: 1px solid var(--border); padding-bottom: 14px; margin-bottom: 24px; }
header h1 { margin: 0; font-size: 1.5rem; }
.nav-btn { display: inline-flex; align-items: center; gap: 6px; padding: 7px 12px; border-radius: 8px;
           background: var(--card); border: 1px solid var(--border); color: var(--text);
           font-size: 0.88rem; font-weight: 600; }
.nav-btn:hover { background: #242a3a; text-decoration: none; }
.meta { color: var(--muted); font-size: 0.9rem; display: flex; flex-wrap: wrap; gap: 14px; }
h2 { font-size: 1.15rem; margin: 28px 0 14px; color: #eceff4; }
.empty { background: var(--card); border: 1px solid var(--border); border-radius: 8px;
         padding: 18px; color: var(--muted); }
.grid { display: grid; grid-template-columns: repeat(auto-fill, minmax(380px, 1fr)); gap: 16px; }
.card { background: var(--card); border: 1px solid var(--border); border-radius: 10px;
        overflow: hidden; display: flex; flex-direction: column; }
.card-head { display: flex; justify-content: space-between; align-items: flex-start; gap: 10px;
             padding: 14px 16px 10px; border-bottom: 1px solid var(--border); }
.ticker { font-weight: 700; font-size: 1.1rem; }
.sub { color: var(--muted); font-size: 0.85rem; margin-top: 2px; }
.badge { padding: 4px 9px; border-radius: 999px; font-weight: 700; font-size: 0.85rem; white-space: nowrap; }
.badge-high { background: rgba(38,166,154,0.18); color: var(--up); border: 1px solid rgba(38,166,154,0.4); }
.badge-mid { background: rgba(255,183,77,0.16); color: var(--warn); border: 1px solid rgba(255,183,77,0.4); }
.thumb { display: block; background: #0f131c; border-bottom: 1px solid var(--border); }
.thumb img { width: 100%; height: auto; display: block; }
.card-body { padding: 12px 16px 14px; font-size: 0.88rem; display: flex; flex-direction: column; gap: 8px; }
.kv { display: flex; flex-wrap: wrap; gap: 12px; }
.kv span { color: var(--muted); }
.kv strong { color: var(--text); }
.pills { display: flex; flex-wrap: wrap; gap: 5px; }
.pill { font-size: 0.75rem; padding: 2px 7px; border-radius: 4px; background: var(--card2); border: 1px solid var(--border); }
.pill-ok { border-color: rgba(38,166,154,0.45); color: #80cbc4; }
.pill-ko { border-color: rgba(239,83,80,0.45); color: #ef9a9a; }
.warn { color: var(--warn); font-size: 0.84rem; }
.ev { color: #81d4fa; font-size: 0.84rem; }
.toolbar { display: flex; justify-content: space-between; align-items: center; gap: 12px; margin-bottom: 10px; flex-wrap: wrap; }
.toolbar input { background: var(--card); color: var(--text); border: 1px solid var(--border);
                 border-radius: 6px; padding: 6px 10px; font-size: 0.9rem; min-width: 240px; }
.table-wrap { overflow-x: auto; border: 1px solid var(--border); border-radius: 8px; background: var(--card); }
table { width: 100%; border-collapse: collapse; font-size: 0.88rem; }
th, td { padding: 9px 11px; text-align: left; border-bottom: 1px solid var(--border); white-space: nowrap; }
th { background: var(--card2); color: var(--muted); font-weight: 600; cursor: pointer; user-select: none; }
th:hover { color: var(--text); }
th.asc::after { content: " ▲"; font-size: 0.7rem; }
th.desc::after { content: " ▼"; font-size: 0.7rem; }
tr:last-child td { border-bottom: none; }
tr:hover td { background: rgba(255,255,255,0.025); }
.num { text-align: right; font-variant-numeric: tabular-nums; }
footer { margin-top: 36px; padding-top: 14px; border-top: 1px solid var(--border);
         color: var(--muted); font-size: 0.82rem; text-align: center; }
"""

JS = """
(function () {
  var table = document.getElementById('history-table');
  if (!table) return;
  var tbody = table.querySelector('tbody');
  var headers = table.querySelectorAll('th[data-col]');
  headers.forEach(function (th, idx) {
    th.addEventListener('click', function () {
      var asc = !th.classList.contains('asc');
      headers.forEach(function (h) { h.classList.remove('asc', 'desc'); });
      th.classList.add(asc ? 'asc' : 'desc');
      var rows = Array.prototype.slice.call(tbody.querySelectorAll('tr'));
      var isNum = th.getAttribute('data-type') === 'num';
      rows.sort(function (a, b) {
        var av = a.children[idx].getAttribute('data-sort') || a.children[idx].textContent.trim();
        var bv = b.children[idx].getAttribute('data-sort') || b.children[idx].textContent.trim();
        if (isNum) {
          var an = parseFloat(av); var bn = parseFloat(bv);
          if (isNaN(an)) an = -1e18;
          if (isNaN(bn)) bn = -1e18;
          return asc ? an - bn : bn - an;
        }
        return asc ? av.localeCompare(bv, 'fr') : bv.localeCompare(av, 'fr');
      });
      rows.forEach(function (r) { tbody.appendChild(r); });
    });
  });
  var filter = document.getElementById('history-filter');
  if (filter) {
    filter.addEventListener('input', function () {
      var q = filter.value.toLowerCase();
      tbody.querySelectorAll('tr').forEach(function (r) {
        r.style.display = r.textContent.toLowerCase().indexOf(q) !== -1 ? '' : 'none';
      });
    });
  }
})();
"""


def _esc(val: Any) -> str:
    return html.escape("" if val is None else str(val), quote=True)


def _to_date(val: Any) -> Optional[date]:
    if val is None or val == "":
        return None
    if isinstance(val, datetime):
        return val.date()
    if isinstance(val, date):
        return val
    try:
        ts = pd.Timestamp(val)
    except (TypeError, ValueError):
        return None
    if pd.isna(ts):
        return None
    return ts.date()


def _fmt_date(val: Any) -> str:
    d = _to_date(val)
    return d.strftime("%d/%m/%Y") if d is not None else "–"


def _rel_chart(chart_path: Optional[str], output_dir: str) -> Optional[str]:
    """Compute a POSIX relative path from ``output_dir`` to ``chart_path``."""
    if not chart_path:
        return None
    raw = str(chart_path).strip()
    if not raw:
        return None
    out_abs = os.path.abspath(output_dir)
    if os.path.isabs(raw):
        try:
            rel = os.path.relpath(raw, out_abs)
        except ValueError:
            rel = raw
    else:
        norm = raw.replace("\\", "/").lstrip("./")
        out_base = os.path.basename(out_abs).strip("/")
        if out_base and norm.startswith(out_base + "/"):
            rel = norm[len(out_base) + 1:]
        elif os.path.exists(os.path.join(out_abs, norm)):
            rel = norm
        elif os.path.exists(raw):
            try:
                rel = os.path.relpath(os.path.abspath(raw), out_abs)
            except ValueError:
                rel = norm
        else:
            rel = norm
    rel = rel.replace("\\", "/")
    return quote(rel, safe="/._-")


def _signal_as_dict(item: Any) -> dict[str, Any]:
    if isinstance(item, Signal):
        return item.to_dict()
    if isinstance(item, dict):
        return item
    raise TypeError(f"Signal attendu, reçu {type(item).__name__}")


def _patterns_text(patterns: list[dict]) -> str:
    parts = []
    for p in patterns or []:
        lbl = p.get("label") or p.get("name") or ""
        st = STATUS_LABEL.get(p.get("status", ""), p.get("status", ""))
        parts.append(f"{lbl} ({st})" if st else str(lbl))
    return ", ".join(parts)


def _render_card(sig: dict[str, Any], output_dir: str, cfg: Optional[dict]) -> str:
    inst = sig.get("instrument") or {}
    ticker = str(inst.get("ticker") or "")
    name = str(inst.get("name") or "")
    idx = index_label(str(inst.get("index") or ""), cfg)
    currency = str(inst.get("currency") or "")
    tf_raw = str(sig.get("timeframe") or "")
    tf = TF_LABEL.get(tf_raw, tf_raw)
    try:
        score = float(sig.get("score") or 0)
    except (TypeError, ValueError):
        score = 0.0
    badge_cls = "badge-high" if score >= 75 else "badge-mid"

    chart_rel = _rel_chart(sig.get("chart_path"), output_dir)
    thumb_html = ""
    if chart_rel:
        thumb_html = (
            f'<a class="thumb" href="{_esc(chart_rel)}" target="_blank" rel="noopener">'
            f'<img src="{_esc(chart_rel)}" alt="Graphique {_esc(ticker)}" loading="lazy">'
            f"</a>"
        )

    vals = sig.get("values") or {}
    kv_items = [
        f"<span>Clôture <strong>{_esc(fmt_num(sig.get('close')))} {_esc(currency)}</strong></span>",
        f"<span>Date <strong>{_esc(_fmt_date(sig.get('asof') or sig.get('date')))}</strong></span>",
    ]
    if "rsi" in vals and vals.get("rsi") is not None:
        kv_items.append(f"<span>RSI <strong>{_esc(fmt_num(vals.get('rsi'), 1))}</strong></span>")
    if sig.get("stop") is not None:
        kv_items.append(f"<span>Stop <strong>{_esc(fmt_num(sig.get('stop')))}</strong></span>")
    if sig.get("target") is not None:
        kv_items.append(f"<span>Objectif <strong>{_esc(fmt_num(sig.get('target')))}</strong></span>")
    if sig.get("risk_reward") is not None:
        kv_items.append(f"<span>R:R <strong>{_esc(fmt_num(sig.get('risk_reward'), 1))}</strong></span>")

    pat_txt = _patterns_text(sig.get("patterns") or [])
    pat_html = f"<div><strong>Figures :</strong> {_esc(pat_txt)}</div>" if pat_txt else ""

    crit = sig.get("criteria") or {}
    pills = []
    for k, ok in crit.items():
        cls = "pill-ok" if ok else "pill-ko"
        mark = "✅" if ok else "❌"
        pills.append(f'<span class="pill {cls}">{mark} {_esc(CRITERIA_LABEL.get(k, k))}</span>')
    pills_html = f'<div class="pills">{"".join(pills)}</div>' if pills else ""

    ev_parts = []
    for ev in sig.get("events") or []:
        ev_parts.append(f"{ev.get('label', '')} ({_fmt_date(ev.get('date'))})")
    ev_html = f'<div class="ev">📅 {_esc(" · ".join(ev_parts))}</div>' if ev_parts else ""

    warns = list(sig.get("warnings") or [])
    div = sig.get("divergence") or {}
    for d in div.get("details") or []:
        if d not in warns:
            warns.append(d)
    warn_html = f'<div class="warn">⚠️ {_esc(" · ".join(str(w) for w in warns))}</div>' if warns else ""

    sub = " · ".join(x for x in (name, idx, tf) if x)
    return (
        '<article class="card">'
        '<div class="card-head">'
        f'<div><div class="ticker"><a href="{_esc(yahoo_url(ticker))}" target="_blank" rel="noopener">'
        f'{_esc(ticker)}</a></div><div class="sub">{_esc(sub)}</div></div>'
        f'<span class="badge {badge_cls}">{score:.0f}/100</span>'
        "</div>"
        f"{thumb_html}"
        '<div class="card-body">'
        f'<div class="kv">{"".join(kv_items)}</div>'
        f"{pat_html}{ev_html}{warn_html}{pills_html}"
        "</div>"
        "</article>"
    )


def _render_history_row(entry: dict[str, Any], output_dir: str, cfg: Optional[dict]) -> str:
    inst = entry.get("instrument") or {}
    ticker = str(inst.get("ticker") or "")
    name = str(inst.get("name") or "")
    idx = index_label(str(inst.get("index") or ""), cfg)
    tf_raw = str(entry.get("timeframe") or "")
    tf = TF_LABEL.get(tf_raw, tf_raw)
    d_raw = entry.get("date") or entry.get("asof")
    d_obj = _to_date(d_raw)
    d_sort = d_obj.isoformat() if d_obj is not None else ""
    score = entry.get("score")
    score_sort = "" if score is None else str(score)
    close = entry.get("close")
    close_sort = "" if close is None else str(close)
    rsi = (entry.get("values") or {}).get("rsi")
    rsi_sort = "" if rsi is None else str(rsi)
    pat_txt = _patterns_text(entry.get("patterns") or []) or "–"

    risk_parts = []
    if entry.get("stop") is not None:
        risk_parts.append(f"S {fmt_num(entry.get('stop'))}")
    if entry.get("target") is not None:
        risk_parts.append(f"O {fmt_num(entry.get('target'))}")
    if entry.get("risk_reward") is not None:
        risk_parts.append(f"R:R {fmt_num(entry.get('risk_reward'), 1)}")
    risk_txt = " / ".join(risk_parts) if risk_parts else "–"

    chart_rel = _rel_chart(entry.get("chart_path"), output_dir)
    chart_cell = (
        f'<a href="{_esc(chart_rel)}" target="_blank" rel="noopener">Voir</a>'
        if chart_rel else "–"
    )
    return (
        "<tr>"
        f'<td data-sort="{_esc(d_sort)}">{_esc(_fmt_date(d_raw))}</td>'
        f'<td><a href="{_esc(yahoo_url(ticker))}" target="_blank" rel="noopener"><strong>{_esc(ticker)}</strong></a></td>'
        f"<td>{_esc(name)}</td>"
        f"<td>{_esc(idx)}</td>"
        f"<td>{_esc(tf)}</td>"
        f'<td class="num" data-sort="{_esc(score_sort)}">{_esc(fmt_num(score, 0))}</td>'
        f'<td class="num" data-sort="{_esc(close_sort)}">{_esc(fmt_num(close))}</td>'
        f'<td class="num" data-sort="{_esc(rsi_sort)}">{_esc(fmt_num(rsi, 1))}</td>'
        f"<td>{_esc(pat_txt)}</td>"
        f"<td>{_esc(risk_txt)}</td>"
        f"<td>{chart_cell}</td>"
        "</tr>"
    )


def write_report(
    signals_today: Iterable[Signal],
    state: Optional[dict],
    cfg: Optional[dict],
    run_info: Optional[dict] = None,
) -> str:
    """Write ``<output_dir>/index.html`` and ``<output_dir>/.nojekyll``; return HTML path."""
    rcfg = (cfg or {}).get("report", {}) or {}
    output_dir = str(rcfg.get("output_dir") or DEFAULT_OUTPUT_DIR)
    try:
        hist_days = int(rcfg.get("history_days", DEFAULT_HISTORY_DAYS))
    except (TypeError, ValueError):
        hist_days = DEFAULT_HISTORY_DAYS

    os.makedirs(output_dir, exist_ok=True)
    nojekyll = os.path.join(output_dir, ".nojekyll")
    if not os.path.exists(nojekyll):
        with open(nojekyll, "w", encoding="utf-8"):
            pass

    ri = run_info or {}
    today = _to_date(ri.get("date")) or date.today()
    sigs = [_signal_as_dict(s) for s in (signals_today or [])]
    sigs.sort(key=lambda s: float(s.get("score") or 0), reverse=True)

    meta_parts = [f"Mis à jour le {today:%d/%m/%Y}"]
    if ri.get("region"):
        meta_parts.append(f"Région : {str(ri['region']).capitalize()}")
    if ri.get("timeframe"):
        meta_parts.append(f"Unité : {TF_LABEL.get(ri['timeframe'], str(ri['timeframe']))}")
    if ri.get("n_scanned") is not None:
        meta_parts.append(f"{ri['n_scanned']} actions analysées")
    meta_parts.append(f"{len(sigs)} signal(aux)")
    if ri.get("n_errors"):
        meta_parts.append(f"{ri['n_errors']} erreur(s)")
    if ri.get("duration") is not None:
        try:
            meta_parts.append(f"Durée : {float(ri['duration']):.0f} s")
        except (TypeError, ValueError):
            pass
    meta_html = "".join(f"<span>{_esc(p)}</span>" for p in meta_parts)

    if sigs:
        cards = "".join(_render_card(s, output_dir, cfg) for s in sigs)
        today_section = f'<div class="grid">{cards}</div>'
    else:
        today_section = '<div class="empty">Aucun signal détecté lors de ce scan.</div>'

    hist = history_since(state or {}, hist_days, today=today)
    if hist:
        rows = "".join(_render_history_row(h, output_dir, cfg) for h in hist)
        hist_section = (
            '<div class="toolbar">'
            '<input id="history-filter" type="search" placeholder="Filtrer (ticker, nom, indice, figure…)" aria-label="Filtrer">'
            f'<span class="sub">{len(hist)} entrée(s)</span>'
            "</div>"
            '<div class="table-wrap"><table id="history-table">'
            "<thead><tr>"
            '<th data-col="0">Date</th>'
            '<th data-col="1">Ticker</th>'
            '<th data-col="2">Nom</th>'
            '<th data-col="3">Indice</th>'
            '<th data-col="4">Unité</th>'
            '<th data-col="5" data-type="num" class="num">Score</th>'
            '<th data-col="6" data-type="num" class="num">Clôture</th>'
            '<th data-col="7" data-type="num" class="num">RSI</th>'
            '<th data-col="8">Figure</th>'
            '<th data-col="9">Stop / Objectif</th>'
            "<th>Graphique</th>"
            "</tr></thead>"
            f"<tbody>{rows}</tbody>"
            "</table></div>"
        )
    else:
        hist_section = '<div class="empty">Aucun signal enregistré sur cette période.</div>'

    doc = (
        "<!DOCTYPE html>\n"
        '<html lang="fr">\n'
        "<head>\n"
        '<meta charset="utf-8">\n'
        '<meta name="viewport" content="width=device-width, initial-scale=1">\n'
        '<meta name="theme-color" content="#131722">\n'
        '<link rel="manifest" href="manifest.json">\n'
        '<link rel="icon" href="icon.svg" type="image/svg+xml">\n'
        "<title>Scanner d'actions – Rapport</title>\n"
        f"<style>{CSS}</style>\n"
        "</head>\n"
        "<body>\n"
        '<div class="wrap">\n'
        "<header>\n"
        "<h1>Scanner d'actions</h1>\n"
        f'<div class="meta">{meta_html}</div>\n'
        '<a class="nav-btn" href="settings.html">⚙️ Réglages</a>\n'
        "</header>\n"
        f"<section><h2>Signaux du dernier scan ({len(sigs)})</h2>{today_section}</section>\n"
        f"<section><h2>Historique des {hist_days} derniers jours</h2>{hist_section}</section>\n"
        "<footer>Information automatique à titre indicatif uniquement — ne constitue pas un conseil en investissement.</footer>\n"
        "</div>\n"
        f"<script>{JS}</script>\n"
        "</body>\n"
        "</html>\n"
    )

    out_path = os.path.join(output_dir, "index.html")
    with open(out_path, "w", encoding="utf-8") as fh:
        fh.write(doc)
    return out_path
