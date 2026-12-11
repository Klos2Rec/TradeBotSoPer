"""Chart rendering for signals (PNG, dark theme).

Candlesticks + volume panel + RSI panel, moving averages, key levels, chart
patterns, stop/target and upcoming corporate events drawn on an extended
(future) timeline.

Implementation note: candles are drawn with plain matplotlib on an integer
x-axis (one slot per bar, like mplfinance with ``show_nontrading=False``).
This gives full control over the empty "future" slots needed to place events
on the timeline, which mplfinance does not support cleanly. Only the 'Agg'
backend is used and no pyplot global state is touched (safe in CI loops).
"""
from __future__ import annotations

import logging
import os
import re
from typing import Any, Optional

import matplotlib

matplotlib.use("Agg")
from matplotlib.backends.backend_agg import FigureCanvasAgg  # noqa: E402
from matplotlib.figure import Figure  # noqa: E402
from matplotlib.ticker import FuncFormatter  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

from .models import Signal  # noqa: E402

log = logging.getLogger(__name__)

# ------------------------------------------------------------------ style ---
BG = "#131722"
PANEL = "#161b26"
GRID = "#2a2e39"
TEXT = "#d1d4dc"
MUTED = "#8a8f9c"
UP = "#26a69a"
DOWN = "#ef5350"
PATTERN_COLOR = "#ffd54f"
SMA_COLORS = {30: "#f5c542", 50: "#42a5f5", 200: "#ab47bc"}
EVENT_COLORS = {"earnings": "#ff9800", "dividend": "#4fc3f7", "split": "#ba68c8", "other": "#bdbdbd"}

MAX_FUTURE_BARS = 40
MIN_FUTURE_BARS = 3
SMA_PERIODS = (30, 50, 200)
RSI_PERIOD = 14

TF_LABEL = {"1d": "Journalier", "1wk": "Hebdo"}
LEVEL_LABEL = {
    "support": "Support",
    "resistance": "Résistance",
    "high_52w": "Plus haut 52 sem.",
    "low_52w": "Plus bas 52 sem.",
    "pivot": "Pivot",
}
STATUS_LABEL = {"completed": "terminée", "forming": "en formation"}


# ---------------------------------------------------------------- helpers ---
def fmt_price(p: Any) -> str:
    """Human price formatting (French-ish: space thousands separator)."""
    try:
        p = float(p)
    except (TypeError, ValueError):
        return "–"
    if not np.isfinite(p):
        return "–"
    a = abs(p)
    if a >= 1000:
        return f"{p:,.0f}".replace(",", " ")
    if a >= 1:
        return f"{p:.2f}"
    return f"{p:.4f}"


def _fmt_volume(v: float, _pos: Any = None) -> str:
    a = abs(v)
    if a >= 1e9:
        return f"{v / 1e9:.1f}G"
    if a >= 1e6:
        return f"{v / 1e6:.1f}M"
    if a >= 1e3:
        return f"{v / 1e3:.0f}k"
    return f"{v:.0f}"


def _to_ts(d: Any) -> Optional[pd.Timestamp]:
    """Convert date/datetime/str/Timestamp to a tz-naive normalised Timestamp."""
    if d is None:
        return None
    try:
        ts = pd.Timestamp(d)
    except (TypeError, ValueError):
        return None
    if ts is pd.NaT or pd.isna(ts):
        return None
    if ts.tzinfo is not None:
        ts = ts.tz_localize(None)
    return ts.normalize()


def _finite(v: Any) -> bool:
    try:
        return v is not None and bool(np.isfinite(float(v)))
    except (TypeError, ValueError):
        return False


def _rsi(close: pd.Series, period: int = RSI_PERIOD) -> pd.Series:
    """Wilder RSI (ewm alpha=1/period, adjust=False)."""
    delta = close.diff()
    gain = delta.clip(lower=0.0)
    loss = -delta.clip(upper=0.0)
    avg_gain = gain.ewm(alpha=1.0 / period, adjust=False, min_periods=period).mean()
    avg_loss = loss.ewm(alpha=1.0 / period, adjust=False, min_periods=period).mean()
    rs = avg_gain / avg_loss.replace(0.0, np.nan)
    rsi = 100.0 - 100.0 / (1.0 + rs)
    rsi = rsi.where(~((avg_loss == 0) & avg_gain.notna()), 100.0)
    return rsi


def _prepare(df: pd.DataFrame, bars: int) -> pd.DataFrame:
    """Copy, sort, add missing SMA/RSI columns (computed on full history), tail."""
    d = df.copy()
    if not isinstance(d.index, pd.DatetimeIndex):
        d.index = pd.to_datetime(d.index)
    if d.index.tz is not None:
        d.index = d.index.tz_localize(None)
    d = d.sort_index()
    d = d[~d.index.duplicated(keep="last")]
    for col in ("Open", "High", "Low", "Close", "Volume"):
        if col not in d.columns:
            if col == "Volume":
                d[col] = 0.0
            elif "Close" in d.columns:
                d[col] = d["Close"]
            else:
                raise ValueError("DataFrame sans colonne Close")
        d[col] = pd.to_numeric(d[col], errors="coerce").astype(float)
    d = d[d["Close"].notna()]
    for n in SMA_PERIODS:
        col = f"sma{n}"
        if col not in d.columns or d[col].isna().all():
            d[col] = d["Close"].rolling(n).mean()
    if "rsi" not in d.columns or d["rsi"].isna().all():
        d["rsi"] = _rsi(d["Close"])
    return d.tail(max(int(bars), 10))


def _future_dates(last: pd.Timestamp, timeframe: str, n: int) -> pd.DatetimeIndex:
    if n <= 0:
        return pd.DatetimeIndex([])
    if timeframe == "1wk":
        return pd.DatetimeIndex([last + pd.Timedelta(weeks=i) for i in range(1, n + 1)])
    return pd.bdate_range(start=last + pd.Timedelta(days=1), periods=n)


def chart_filename(signal: Signal) -> str:
    """Suggested file name, e.g. ``AIR.PA_1d_20261210.png`` (unique per day)."""
    safe = re.sub(r"[^A-Za-z0-9._-]", "_", signal.instrument.ticker)
    asof = _to_ts(signal.asof)
    stamp = asof.strftime("%Y%m%d") if asof is not None else "na"
    return f"{safe}_{signal.timeframe}_{stamp}.png"


def _style_axis(ax: Any) -> None:
    ax.set_facecolor(PANEL)
    ax.tick_params(colors=TEXT, labelsize=8)
    for spine in ax.spines.values():
        spine.set_color(GRID)
    ax.grid(True, color=GRID, linewidth=0.5, alpha=0.8)
    ax.yaxis.tick_right()
    ax.yaxis.set_label_position("right")


_BOX = dict(boxstyle="round,pad=0.2", facecolor=BG, edgecolor="none", alpha=0.75)


DEFAULT_BARS = {"1d": 252, "1wk": 54}  # ~12 derniers mois


# ------------------------------------------------------------------- main ---
def render_chart(signal: Signal, df: pd.DataFrame, path: str, bars: Optional[int] = None) -> str:
    """Render the signal chart to ``path`` (PNG) and return the path.

    Also sets ``signal.chart_path``. Raises ValueError if ``df`` is empty.
    """
    if df is None or len(df) == 0:
        raise ValueError("Aucune donnée pour le graphique")
    n_bars = int(bars) if bars is not None else DEFAULT_BARS.get(signal.timeframe, 252)
    d = _prepare(df, n_bars)
    if len(d) == 0:
        raise ValueError("Aucune donnée exploitable pour le graphique")

    dates = pd.DatetimeIndex(d.index)
    n = len(dates)
    first, last = dates[0].normalize(), dates[-1].normalize()
    timeframe = signal.timeframe

    # --- events -> x positions (past bars or future slots) ---
    fut_all = _future_dates(last, timeframe, MAX_FUTURE_BARS)
    ev_positions: list[tuple[int, Any, pd.Timestamp]] = []
    needed_future = 0
    for ev in signal.events or []:
        ts = _to_ts(getattr(ev, "date", None))
        if ts is None or ts < first:
            continue
        if ts <= last:
            pos = int(min(dates.searchsorted(ts), n - 1))
        else:
            k = int(fut_all.searchsorted(ts))
            if k >= MAX_FUTURE_BARS:
                log.debug("event %s beyond chart horizon", ts)
                continue
            pos = n + k
            needed_future = max(needed_future, k + 1)
        ev_positions.append((pos, ev, ts))
    n_future = int(min(MAX_FUTURE_BARS, max(MIN_FUTURE_BARS, needed_future + 3)))
    all_dates = dates.append(fut_all[:n_future])
    total = len(all_dates)

    def bar_pos(t: Any) -> Optional[int]:
        ts = _to_ts(t)
        if ts is None or ts < first or ts > last:
            return None
        return int(min(dates.searchsorted(ts), n - 1))

    x = np.arange(n)
    o = d["Open"].to_numpy(dtype=float)
    h = d["High"].to_numpy(dtype=float)
    lo = d["Low"].to_numpy(dtype=float)
    c = d["Close"].to_numpy(dtype=float)
    vol = d["Volume"].fillna(0.0).to_numpy(dtype=float)
    # Repair missing O/H/L with Close.
    o = np.where(np.isfinite(o), o, c)
    h = np.where(np.isfinite(h), h, np.maximum(o, c))
    lo = np.where(np.isfinite(lo), lo, np.minimum(o, c))
    close = float(signal.close) if _finite(signal.close) else float(c[-1])

    fig = Figure(figsize=(12.8, 9.0), dpi=100, facecolor=BG)
    FigureCanvasAgg(fig)
    gs = fig.add_gridspec(3, 1, height_ratios=[5.0, 1.2, 1.6], hspace=0.06)
    ax = fig.add_subplot(gs[0])
    axv = fig.add_subplot(gs[1], sharex=ax)
    axr = fig.add_subplot(gs[2], sharex=ax)
    for a in (ax, axv, axr):
        _style_axis(a)
    fig.subplots_adjust(left=0.04, right=0.93, top=0.92, bottom=0.06)

    # --- future zone ---
    if total > n:
        for a in (ax, axv, axr):
            a.axvspan(n - 0.5, total - 0.5, color="#ffffff", alpha=0.035, linewidth=0)
        ax.text(n + (total - n) / 2 - 0.5, 0.01, "à venir", transform=ax.get_xaxis_transform(),
                ha="center", va="bottom", color=MUTED, fontsize=8, style="italic")

    # --- candles ---
    up = c >= o
    colors = np.where(up, UP, DOWN)
    ax.vlines(x, lo, h, colors=list(colors), linewidth=0.8)
    span = float(np.nanmax(h) - np.nanmin(lo)) if n else 0.0
    min_body = span * 0.0015 if span > 0 else max(abs(close) * 1e-4, 1e-6)
    body = np.maximum(np.abs(c - o), min_body)
    ax.bar(x, body, bottom=np.minimum(o, c), width=0.62, color=list(colors),
           edgecolor=list(colors), linewidth=0.4)

    # --- moving averages ---
    for p in SMA_PERIODS:
        col = f"sma{p}"
        if col in d.columns and d[col].notna().any():
            ax.plot(x, d[col].to_numpy(dtype=float), color=SMA_COLORS.get(p, TEXT),
                    linewidth=1.2, label=f"MM{p}")

    # --- y-limits (computed before decorations; axhline would autoscale) ---
    pmin, pmax = float(np.nanmin(lo)), float(np.nanmax(h))
    rng = max(pmax - pmin, abs(pmax) * 0.01, 1e-6)
    band_lo, band_hi = pmin - 0.30 * rng, pmax + 0.30 * rng

    def in_band(v: Any) -> bool:
        return _finite(v) and band_lo <= float(v) <= band_hi

    extra = [float(v) for v in (signal.stop, signal.target) if in_band(v)]
    for pat in signal.patterns or []:
        if in_band(pat.neckline):
            extra.append(float(pat.neckline))
    ymin = min([pmin] + extra)
    ymax = max([pmax] + extra)
    pad = (ymax - ymin) * 0.05 or rng * 0.05
    ylim = (ymin - pad, ymax + pad)

    # --- key levels ---
    for lv in signal.levels or []:
        if not in_band(getattr(lv, "price", None)):
            continue
        price = float(lv.price)
        kind = getattr(lv, "kind", "pivot")
        is_res = kind in ("resistance", "high_52w") or (kind == "pivot" and price > close)
        color = DOWN if is_res else UP
        strength = int(getattr(lv, "strength", 1) or 1)
        ax.axhline(price, color=color, linewidth=0.7 + 0.15 * min(strength, 5), alpha=0.7)
        ax.text(0.5, price, f"{LEVEL_LABEL.get(kind, kind)} {fmt_price(price)}",
                color=color, fontsize=7.5, ha="left", va="bottom", bbox=_BOX)

    # --- patterns ---
    for pat in signal.patterns or []:
        status = STATUS_LABEL.get(getattr(pat, "status", ""), str(getattr(pat, "status", "")))
        label = f"{pat.label} ({status})"
        pts: list[tuple[int, float]] = []
        for pt in getattr(pat, "points", None) or []:
            try:
                t, pr = pt[0], float(pt[1])
            except (TypeError, ValueError, IndexError):
                continue
            pos = bar_pos(t)
            if pos is not None and np.isfinite(pr):
                pts.append((pos, pr))
        pts.sort(key=lambda q: q[0])
        if pts:
            ax.plot([q[0] for q in pts], [q[1] for q in pts], color=PATTERN_COLOR,
                    linewidth=1.4, marker="o", markersize=4, alpha=0.9)
        if in_band(pat.neckline):
            neck = float(pat.neckline)
            start_pos = bar_pos(pat.start)
            x0 = pts[0][0] if pts else (start_pos if start_pos is not None else max(0, n - 40))
            x1 = min(total - 1, n + 2)
            ax.hlines(neck, x0, x1, colors=PATTERN_COLOR, linestyles="--", linewidth=1.2)
            lx = pts[-1][0] if pts else x0
            ax.text(lx, neck, f" {label} – cou {fmt_price(neck)}", color=PATTERN_COLOR,
                    fontsize=8.5, ha="right" if lx > n * 0.7 else "left", va="bottom", bbox=_BOX)
        elif pts:
            lx, ly = pts[-1]
            ax.text(lx, ly, f" {label}", color=PATTERN_COLOR, fontsize=8.5, ha="right",
                    va="bottom", bbox=_BOX)
        else:  # candlestick pattern on the last bars
            ax.annotate(label, xy=(n - 1, lo[-1]), xytext=(n - 1, lo[-1] - 0.06 * rng),
                        color=PATTERN_COLOR, fontsize=8.5, ha="right", va="top",
                        arrowprops=dict(arrowstyle="->", color=PATTERN_COLOR, lw=1.0), bbox=_BOX)

    # --- stop / target ---
    right_x = total - 1
    if in_band(signal.stop):
        ax.axhline(float(signal.stop), color=DOWN, linestyle=":", linewidth=1.5)
        ax.text(right_x, float(signal.stop), f"Stop {fmt_price(signal.stop)}", color=DOWN,
                fontsize=8.5, ha="right", va="top", bbox=_BOX)
    if in_band(signal.target):
        ax.axhline(float(signal.target), color=UP, linestyle=":", linewidth=1.5)
        ax.text(right_x, float(signal.target), f"Objectif {fmt_price(signal.target)}", color=UP,
                fontsize=8.5, ha="right", va="bottom", bbox=_BOX)
    # last close marker
    ax.axhline(close, color=TEXT, linewidth=0.5, alpha=0.35)
    ax.text(right_x, close, f"{fmt_price(close)}", color=TEXT, fontsize=8, ha="right",
            va="center", bbox=dict(boxstyle="round,pad=0.2", facecolor=GRID, edgecolor="none"))

    # --- events (vertical lines on all panels) ---
    for pos, ev, ts in ev_positions:
        color = EVENT_COLORS.get(getattr(ev, "kind", "other"), EVENT_COLORS["other"])
        for a in (ax, axv, axr):
            a.axvline(pos, color=color, linestyle="--", linewidth=1.0, alpha=0.85)
        ax.text(pos, 0.98, f"{ev.label} {ts:%d/%m}", transform=ax.get_xaxis_transform(),
                rotation=90, ha="right", va="top", color=color, fontsize=8.5, bbox=_BOX)

    ax.set_ylim(*ylim)
    ax.set_xlim(-1, total)
    if ax.get_legend_handles_labels()[0]:
        ax.legend(loc="upper left", fontsize=8, facecolor=PANEL, edgecolor=GRID,
                  labelcolor=TEXT, framealpha=0.85)

    # --- volume ---
    vcolors = np.where(up, UP, DOWN)
    axv.bar(x, vol, width=0.62, color=list(vcolors), alpha=0.55)
    if "vol_avg" in d.columns and d["vol_avg"].notna().any():
        axv.plot(x, d["vol_avg"].to_numpy(dtype=float), color=MUTED, linewidth=1.0)
    axv.yaxis.set_major_formatter(FuncFormatter(_fmt_volume))
    axv.set_ylabel("Volume", color=MUTED, fontsize=8)
    if np.nanmax(vol) > 0:
        axv.set_ylim(0, float(np.nanmax(vol)) * 1.15)

    # --- RSI ---
    rsi = d["rsi"].to_numpy(dtype=float)
    axr.axhspan(30, 50, color=UP, alpha=0.07, linewidth=0)
    axr.axhline(70, color=DOWN, linewidth=0.8, linestyle="--")
    axr.axhline(50, color=MUTED, linewidth=0.8, linestyle="--")
    axr.axhline(30, color=UP, linewidth=0.8, linestyle="--")
    axr.plot(x, rsi, color="#e0b0ff", linewidth=1.2)
    axr.set_ylim(0, 100)
    axr.set_yticks([30, 50, 70])
    axr.set_ylabel(f"RSI {RSI_PERIOD}", color=MUTED, fontsize=8)

    # --- x ticks (dates, including future slots) ---
    step = max(1, total // 9)
    ticks = list(range(0, total, step))
    fmt = "%d/%m/%y"
    axr.set_xticks(ticks)
    axr.set_xticklabels([all_dates[t].strftime(fmt) for t in ticks])
    ax.tick_params(labelbottom=False)
    axv.tick_params(labelbottom=False)

    # --- titles ---
    inst = signal.instrument
    tf = TF_LABEL.get(timeframe, timeframe)
    tf_badge = "JOURNALIER (1J)" if timeframe == "1d" else "HEBDO (1S)" if timeframe == "1wk" else str(timeframe).upper()
    tf_color = "#42a5f5" if timeframe == "1d" else "#ffb74d"
    try:
        score = f"{float(signal.score):.0f}"
    except (TypeError, ValueError):
        score = "?"
    fig.suptitle(f"{inst.ticker} – {inst.name} – {tf} – score {score}/100",
                 x=0.04, y=0.975, ha="left", color=TEXT, fontsize=14, fontweight="bold")
    fig.text(
        0.93, 0.968, f"  {tf_badge}  ",
        ha="right", va="center", color=tf_color, fontsize=11, fontweight="bold",
        bbox=dict(boxstyle="round,pad=0.35", facecolor=PANEL, edgecolor=tf_color, linewidth=1.2),
    )
    asof = _to_ts(signal.asof)
    sub = [f"Clôture {fmt_price(close)}"]
    if asof is not None:
        sub[0] += f" au {asof:%d/%m/%Y}"
    rv = (signal.values or {}).get("rsi")
    if _finite(rv):
        sub.append(f"RSI {float(rv):.1f}")
    if _finite(signal.risk_reward):
        sub.append(f"R:R {float(signal.risk_reward):.1f}")
    ax.set_title("  ·  ".join(sub), loc="left", color=MUTED, fontsize=9)

    out_dir = os.path.dirname(os.path.abspath(path))
    os.makedirs(out_dir, exist_ok=True)
    fig.savefig(path, facecolor=BG, dpi=100)
    fig.clf()
    signal.chart_path = path
    return path
