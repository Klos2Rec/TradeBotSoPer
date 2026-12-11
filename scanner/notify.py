"""Telegram notifications (HTML parse mode, French messages)."""
from __future__ import annotations

import html
import logging
import os
import time
from datetime import date
from typing import Any, Iterable, Optional
from urllib.parse import quote

import pandas as pd
import requests

from .models import Signal

log = logging.getLogger(__name__)

API_URL = "https://api.telegram.org/bot{token}/{method}"
CAPTION_LIMIT = 1024
MESSAGE_LIMIT = 4096
MAX_ATTEMPTS = 4
TIMEOUT = 30

TF_LABEL = {"1d": "Journalier", "1wk": "Hebdo"}
STATUS_LABEL = {"completed": "terminée", "forming": "en formation"}

CRITERIA_LABEL = {
    "trend_ma_order": "Tendance MM200 < MM50 < MM30",
    "rsi_range": "RSI entre 30 et 50",
    "momentum_cross": "Momentum 10 repasse au-dessus de 0",
    "liquidity": "Liquidité suffisante",
    "volume_confirmation": "Volume en hausse",
    "no_divergence": "Aucune divergence RSI",
    "reversal_pattern": "Figure de retournement haussière",
    "weekly_trend": "Tendance hebdomadaire haussière",
    "market_regime": "Marché au-dessus de sa MM200",
}

INDEX_LABEL = {
    "cac40": "CAC 40", "sbf120": "SBF 120", "dax40": "DAX 40", "eurostoxx50": "Euro Stoxx 50",
    "ftse100": "FTSE 100", "aex": "AEX", "sp500": "S&P 500", "nasdaq100": "Nasdaq 100",
    "nikkei225": "Nikkei 225", "hangseng": "Hang Seng", "crypto": "Crypto", "extra": "Hors indice",
}

EVENT_EMOJI = {"earnings": "📢", "dividend": "💶", "split": "✂️", "other": "📅"}


# ---------------------------------------------------------------- helpers ---
def esc(s: Any) -> str:
    """Escape text for Telegram HTML (&, <, > and quotes)."""
    return html.escape("" if s is None else str(s), quote=True)


def fmt_num(v: Any, digits: int = 2) -> str:
    try:
        f = float(v)
    except (TypeError, ValueError):
        return "–"
    if f != f or f in (float("inf"), float("-inf")):
        return "–"
    if abs(f) >= 1000:
        return f"{f:,.0f}".replace(",", " ")
    if 0 < abs(f) < 1 and digits <= 2:
        return f"{f:.4f}"
    return f"{f:.{digits}f}"


def _to_date(d: Any) -> Optional[date]:
    if d is None:
        return None
    try:
        ts = pd.Timestamp(d)
    except (TypeError, ValueError):
        return None
    if pd.isna(ts):
        return None
    return ts.date()


def index_label(index_key: str, cfg: Optional[dict] = None) -> str:
    try:
        lbl = (cfg or {}).get("indices", {}).get(index_key, {}).get("label")
        if lbl:
            return str(lbl)
    except AttributeError:
        pass
    return INDEX_LABEL.get(index_key, index_key or "")


def yahoo_url(ticker: str) -> str:
    return "https://finance.yahoo.com/quote/" + quote(str(ticker), safe="")


def _criteria_order(signal: Signal, cfg: Optional[dict]) -> list[str]:
    keys = list((cfg or {}).get("criteria", {}) or {})
    ordered = [k for k in keys if k in signal.criteria]
    return ordered + [k for k in signal.criteria if k not in ordered]


# ---------------------------------------------------------------- message ---
def format_message(signal: Signal, cfg: Optional[dict] = None, today: Optional[date] = None) -> str:
    """Build the Telegram HTML message for one signal (French)."""
    inst = signal.instrument
    tf = TF_LABEL.get(signal.timeframe, signal.timeframe)
    today = today or date.today()
    asof = _to_date(signal.asof)
    lines: list[str] = []

    head = "🟢" if signal.passed else "🟡"
    lines.append(f"{head} <b>Signal d'achat potentiel – {esc(inst.ticker)}</b>")
    sub = [f"<b>{esc(inst.name)}</b>"]
    idx = index_label(inst.index, cfg)
    if idx:
        sub.append(esc(idx))
    sub.append(esc(tf))
    lines.append(" · ".join(sub))
    close_line = f"Clôture : <b>{fmt_num(signal.close)}</b>"
    if inst.currency:
        close_line += f" {esc(inst.currency)}"
    if asof:
        close_line += f" (au {asof:%d/%m/%Y})"
    lines.append(close_line)
    try:
        lines.append(f"Score : <b>{float(signal.score):.0f}/100</b>")
    except (TypeError, ValueError):
        pass

    # criteria
    if signal.criteria:
        lines.append("")
        lines.append("<b>Critères</b>")
        for k in _criteria_order(signal, cfg):
            ok = bool(signal.criteria.get(k))
            lines.append(f"{'✅' if ok else '❌'} {esc(CRITERIA_LABEL.get(k, k))}")

    # indicator values
    v = signal.values or {}
    vals = []
    if "rsi" in v:
        vals.append(f"RSI {fmt_num(v.get('rsi'), 1)}")
    if "mom" in v:
        vals.append(f"Mom10 {fmt_num(v.get('mom'))}")
    if "vol_ratio" in v:
        vals.append(f"Vol. x{fmt_num(v.get('vol_ratio'), 1)}")
    if "bars_since_cross" in v and v.get("bars_since_cross") is not None:
        vals.append(f"croisement il y a {fmt_num(v.get('bars_since_cross'), 0)} bougie(s)")
    if vals:
        lines.append(" · ".join(esc(x) for x in vals))

    # patterns
    if signal.patterns:
        lines.append("")
        lines.append("<b>Figures</b>")
        for p in signal.patterns:
            status = STATUS_LABEL.get(p.status, p.status)
            txt = f"• {esc(p.label)} – <i>{esc(status)}</i>"
            extra = []
            try:
                extra.append(f"confiance {float(p.confidence) * 100:.0f} %")
            except (TypeError, ValueError):
                pass
            if p.neckline is not None:
                extra.append(f"ligne de cou {fmt_num(p.neckline)}")
            if p.target is not None:
                extra.append(f"objectif {fmt_num(p.target)}")
            if extra:
                txt += " (" + esc(", ".join(extra)) + ")"
            lines.append(txt)

    # risk management
    risk = []
    if signal.stop is not None:
        risk.append(f"Stop : {fmt_num(signal.stop)}")
    if signal.target is not None:
        risk.append(f"Objectif : {fmt_num(signal.target)}")
    if signal.risk_reward is not None:
        risk.append(f"R:R {fmt_num(signal.risk_reward, 1)}")
    if risk:
        lines.append("")
        lines.append("🎯 " + esc(" | ".join(risk)))

    # events
    upcoming = []
    for ev in signal.events or []:
        d = _to_date(ev.date)
        if d is None or d < today:
            continue
        upcoming.append((d, ev))
    upcoming.sort(key=lambda t: t[0])
    if upcoming:
        lines.append("")
        lines.append("<b>Événements à venir</b>")
        for d, ev in upcoming:
            days = (d - today).days
            when = "aujourd'hui" if days == 0 else f"dans {days} j"
            emoji = EVENT_EMOJI.get(ev.kind, "📅")
            lines.append(f"{emoji} {esc(ev.label)} – {d:%d/%m/%Y} ({when})")

    # warnings + divergence details
    warns = list(signal.warnings or [])
    if signal.divergence is not None:
        warns += [d for d in (signal.divergence.details or []) if d not in warns]
    if warns:
        lines.append("")
        lines.append("<b>⚠️ Avertissements</b>")
        for w in warns:
            lines.append(f"• {esc(w)}")

    lines.append("")
    lines.append(f'<a href="{esc(yahoo_url(inst.ticker))}">Voir sur Yahoo Finance</a>')
    lines.append("<i>Information automatique, pas un conseil en investissement.</i>")
    return "\n".join(lines)


# --------------------------------------------------------------- telegram ---
def _credentials() -> tuple[Optional[str], Optional[str]]:
    token = (os.environ.get("TELEGRAM_BOT_TOKEN") or "").strip() or None
    chat = (os.environ.get("TELEGRAM_CHAT_ID") or "").strip() or None
    return token, chat


def _post(token: str, method: str, data: dict, image_path: Optional[str] = None) -> bool:
    """POST to the Bot API with retries (429 -> retry_after, network errors -> backoff)."""
    url = API_URL.format(token=token, method=method)
    for attempt in range(1, MAX_ATTEMPTS + 1):
        try:
            if image_path:
                with open(image_path, "rb") as fh:
                    resp = requests.post(url, data=data, files={"photo": fh}, timeout=TIMEOUT)
            else:
                resp = requests.post(url, data=data, timeout=TIMEOUT)
        except requests.RequestException as exc:
            log.warning("Telegram %s: erreur réseau (%s), tentative %d/%d", method, exc, attempt, MAX_ATTEMPTS)
            time.sleep(min(2 ** attempt, 30))
            continue
        if resp.status_code == 200:
            return True
        try:
            payload = resp.json()
        except ValueError:
            payload = {}
        if resp.status_code == 429:
            retry = 5
            try:
                retry = int((payload.get("parameters") or {}).get("retry_after", 5))
            except (TypeError, ValueError, AttributeError):
                pass
            log.warning("Telegram %s: limite atteinte, nouvel essai dans %ss", method, retry)
            time.sleep(min(max(retry, 1), 120))
            continue
        if resp.status_code >= 500:
            log.warning("Telegram %s: erreur serveur %s, tentative %d/%d", method, resp.status_code, attempt, MAX_ATTEMPTS)
            time.sleep(min(2 ** attempt, 30))
            continue
        desc = payload.get("description") if isinstance(payload, dict) else None
        log.error("Telegram %s: échec HTTP %s %s", method, resp.status_code, desc or "")
        return False
    log.error("Telegram %s: abandon après %d tentatives", method, MAX_ATTEMPTS)
    return False


def _split_text(text: str, limit: int = MESSAGE_LIMIT - 96) -> list[str]:
    """Split on line boundaries so HTML tags (one per line) stay balanced."""
    chunks: list[str] = []
    cur = ""
    for line in text.split("\n"):
        while len(line) > limit:  # pathological single long line
            if cur:
                chunks.append(cur)
                cur = ""
            chunks.append(line[:limit])
            line = line[limit:]
        candidate = f"{cur}\n{line}" if cur else line
        if len(candidate) > limit:
            chunks.append(cur)
            cur = line
        else:
            cur = candidate
    if cur:
        chunks.append(cur)
    return chunks or [""]


def _short_caption(text: str, limit: int = CAPTION_LIMIT - 24) -> str:
    """First lines of the message (header) fitting in a photo caption."""
    out = ""
    for line in text.split("\n"):
        candidate = f"{out}\n{line}" if out else line
        if len(candidate) > limit or (out and line == ""):
            break
        out = candidate
    return out or text[:limit]


def send_telegram(text: str, image_path: Optional[str] = None, cfg: Optional[dict] = None) -> bool:
    """Send ``text`` (HTML) to Telegram, with an optional photo. Returns success."""
    tcfg = (cfg or {}).get("telegram", {}) or {}
    if cfg is not None and not tcfg.get("enabled", True):
        log.info("Telegram désactivé dans la configuration")
        return False
    token, chat = _credentials()
    if not token or not chat:
        log.error("TELEGRAM_BOT_TOKEN ou TELEGRAM_CHAT_ID manquant : message non envoyé")
        return False
    if image_path and (not tcfg.get("send_chart", True) or not os.path.isfile(image_path)):
        if tcfg.get("send_chart", True):
            log.warning("Image introuvable : %s", image_path)
        image_path = None

    base = {"chat_id": chat, "parse_mode": "HTML"}
    if image_path:
        if len(text) <= CAPTION_LIMIT:
            return _post(token, "sendPhoto", {**base, "caption": text}, image_path)
        ok = _post(token, "sendPhoto", {**base, "caption": _short_caption(text)}, image_path)
        for chunk in _split_text(text):
            ok = _post(token, "sendMessage", {**base, "text": chunk, "disable_web_page_preview": "true"}) and ok
        return ok
    ok = True
    for chunk in _split_text(text):
        ok = _post(token, "sendMessage", {**base, "text": chunk, "disable_web_page_preview": "true"}) and ok
    return ok


def notify_signal(signal: Signal, cfg: Optional[dict] = None) -> bool:
    """Convenience: format + send one signal with its chart (if any)."""
    return send_telegram(format_message(signal, cfg), signal.chart_path, cfg)


# ---------------------------------------------------------------- summary ---
def format_summary(signals: Iterable[Signal], run_info: dict, cfg: Optional[dict] = None) -> str:
    sigs = sorted(list(signals or []), key=lambda s: float(s.score or 0), reverse=True)
    tcfg = (cfg or {}).get("telegram", {}) or {}
    max_n = int(tcfg.get("max_signals_per_run", 15) or 15)
    ri = run_info or {}
    region = ri.get("region")
    tf = ri.get("timeframe")
    d = _to_date(ri.get("date")) or date.today()
    title = f"📊 <b>Scan du {d:%d/%m/%Y}</b>"
    tags = []
    if region:
        tags.append(str(region).capitalize())
    if tf:
        tags.append(TF_LABEL.get(tf, str(tf)))
    if tags:
        title += " – " + esc(" · ".join(tags))
    lines = [title]
    stats = []
    if ri.get("n_scanned") is not None:
        stats.append(f"{ri.get('n_scanned')} actions analysées")
    stats.append(f"{len(sigs)} signal(aux)")
    if ri.get("n_errors"):
        stats.append(f"{ri.get('n_errors')} erreur(s)")
    if ri.get("duration") is not None:
        try:
            stats.append(f"durée {float(ri['duration']):.0f} s")
        except (TypeError, ValueError):
            pass
    lines.append(esc(" · ".join(stats)))
    if not sigs:
        lines.append("Aucun signal aujourd'hui.")
    else:
        lines.append("")
        for s in sigs[:max_n]:
            lines.append(
                f"• <b>{esc(s.instrument.ticker)}</b> {esc(s.instrument.name)} "
                f"({esc(TF_LABEL.get(s.timeframe, s.timeframe))}) – {float(s.score or 0):.0f}/100"
            )
        if len(sigs) > max_n:
            lines.append(f"… et {len(sigs) - max_n} autre(s)")
    url = ri.get("report_url")
    if url:
        lines.append("")
        lines.append(f'<a href="{esc(url)}">Rapport complet</a>')
    return "\n".join(lines)


def send_summary(signals: Iterable[Signal], run_info: dict, cfg: Optional[dict] = None) -> bool:
    """Send a short recap. Skipped (returns False) when empty and send_empty_summary is false."""
    sigs = list(signals or [])
    tcfg = (cfg or {}).get("telegram", {}) or {}
    if not sigs and not tcfg.get("send_empty_summary", False):
        log.info("Aucun signal : résumé non envoyé (send_empty_summary=false)")
        return False
    return send_telegram(format_summary(sigs, run_info, cfg), None, cfg)
