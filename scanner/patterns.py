"""Bullish reversal pattern detection (pure pandas / numpy).

Chart patterns: double bottom, triple bottom, inverse head & shoulders,
falling wedge. Candlesticks (last 3 bars): hammer, bullish engulfing,
morning star, piercing line.

Status rules (chart patterns):
* ``completed``: the close broke above the neckline after the last trough,
  the first breakout close is at most ``patterns.completed_max_bars`` bars old
  and the last close is still above the neckline.
* ``forming``: last close below the neckline but within
  ``patterns.forming_tolerance_pct`` percent of it.
"""
from __future__ import annotations

from typing import Any, Callable, Optional

import numpy as np
import pandas as pd

from .models import Pattern

LABELS = {
    "double_bottom": "Double creux",
    "triple_bottom": "Triple creux",
    "inverse_head_shoulders": "Épaule-Tête-Épaule inversée",
    "falling_wedge": "Biseau descendant",
    "hammer": "Marteau",
    "bullish_engulfing": "Avalement haussier",
    "morning_star": "Étoile du matin",
    "piercing": "Ligne pénétrante",
}

# Minimum depth (neckline vs trough) for a chart pattern, in percent.
DEFAULT_MIN_DEPTH_PCT = 2.0


# --------------------------------------------------------------------------- utils
def _get_tf(value: Any, timeframe: str, default: Any) -> Any:
    if isinstance(value, dict):
        return value.get(timeframe, value.get("1d", default))
    return default if value is None else value


def _pcfg(cfg: dict[str, Any] | None) -> dict[str, Any]:
    return (cfg or {}).get("patterns", {}) or {}


def find_pivots(series: pd.Series | np.ndarray, order: int) -> tuple[np.ndarray, np.ndarray]:
    """Return (lows_idx, highs_idx): integer positions of confirmed pivots.

    A bar ``i`` is a pivot low when its value is strictly lower than the
    ``order`` previous values and lower or equal to the ``order`` next values
    (so a flat bottom yields only its first bar). Pivot highs symmetrically.
    The last ``order`` bars can never be pivots (not confirmed yet).
    """
    values = np.asarray(series, dtype=float)
    n = len(values)
    order = max(int(order), 1)
    lows: list[int] = []
    highs: list[int] = []
    for i in range(order, n - order):
        v = values[i]
        if np.isnan(v):
            continue
        left = values[i - order:i]
        right = values[i + 1:i + order + 1]
        if np.isnan(left).any() or np.isnan(right).any():
            continue
        if v < left.min() and v <= right.min():
            lows.append(i)
        if v > left.max() and v >= right.max():
            highs.append(i)
    return np.array(lows, dtype=int), np.array(highs, dtype=int)


def _status(
    close: np.ndarray,
    low: np.ndarray,
    neck: np.ndarray,
    t_last: int,
    floor: float,
    cfg: dict[str, Any],
) -> Optional[str]:
    """Return 'completed', 'forming' or None for a pattern.

    ``neck`` holds the neckline value for every bar (horizontal or sloped),
    ``t_last`` is the position of the last trough, ``floor`` the price under
    which the pattern is invalidated.
    """
    pc = _pcfg(cfg)
    n = len(close)
    if t_last >= n - 1:
        return None
    max_bars = int(pc.get("completed_max_bars", 5))
    tol = float(pc.get("forming_tolerance_pct", 3.0))
    # Invalidation: price went back below the trough area.
    if np.nanmin(low[t_last + 1:]) < floor:
        return None
    c = close[-1]
    nk = neck[-1]
    if not np.isfinite(nk) or nk <= 0:
        return None
    if c > nk:
        above = np.where(close[t_last + 1:] > neck[t_last + 1:])[0]
        if len(above) == 0:
            return None
        j = t_last + 1 + int(above[0])
        return "completed" if (n - 1 - j) <= max_bars else None
    if (nk - c) / nk * 100.0 <= tol:
        return "forming"
    return None


def _ts(index: pd.Index, i: int) -> pd.Timestamp:
    return pd.Timestamp(index[int(i)])


# ------------------------------------------------------------- chart patterns
def _bottoms(
    w: pd.DataFrame, lows_idx: np.ndarray, count: int, cfg: dict[str, Any]
) -> Optional[Pattern]:
    """Double (count=2) or triple (count=3) bottom on the most recent pivots."""
    pc = _pcfg(cfg)
    tol = float(pc.get("tolerance_pct", 3.0))
    min_depth = float(pc.get("min_depth_pct", DEFAULT_MIN_DEPTH_PCT))
    close = w["Close"].to_numpy(dtype=float)
    high = w["High"].to_numpy(dtype=float)
    low = w["Low"].to_numpy(dtype=float)
    n = len(w)
    name = "double_bottom" if count == 2 else "triple_bottom"
    if len(lows_idx) < count:
        return None
    # Try groups of consecutive pivots, most recent first (max 3 shifts back).
    for shift in range(0, min(3, len(lows_idx) - count + 1)):
        end = len(lows_idx) - shift
        grp = lows_idx[end - count:end]
        vals = low[grp]
        lo, hi = vals.min(), vals.max()
        if lo <= 0 or (hi - lo) / lo * 100.0 > tol:
            continue
        i_first, i_last = int(grp[0]), int(grp[-1])
        if i_last - i_first < 4:
            continue
        # No deeper low between the troughs.
        if low[i_first:i_last + 1].min() < lo * (1 - tol / 100.0):
            continue
        seg = high[i_first:i_last + 1]
        k = int(np.argmax(seg))
        neck_val = float(seg[k])
        if (neck_val - lo) / neck_val * 100.0 < min_depth:
            continue
        neck = np.full(n, neck_val)
        status = _status(close, low, neck, i_last, lo * (1 - tol / 100.0), cfg)
        if status is None:
            continue
        equality = 1.0 - (hi - lo) / lo * 100.0 / max(tol, 1e-9)  # 1 = perfect
        base = 0.75 if status == "completed" else 0.55
        if count == 3:
            base += 0.05
        conf = float(np.clip(base + 0.1 * equality, 0.0, 1.0))
        points = [(_ts(w.index, i), float(low[i])) for i in grp]
        points.insert(1, (_ts(w.index, i_first + k), neck_val))
        points.sort(key=lambda p: p[0])
        return Pattern(
            name=name,
            label=LABELS[name],
            status=status,  # type: ignore[arg-type]
            confidence=conf,
            neckline=neck_val,
            target=float(neck_val + (neck_val - lo)),
            points=points,
            start=_ts(w.index, i_first),
            end=_ts(w.index, n - 1),
        )
    return None


def _line(x1: float, y1: float, x2: float, y2: float, n: int) -> np.ndarray:
    slope = (y2 - y1) / (x2 - x1) if x2 != x1 else 0.0
    xs = np.arange(n, dtype=float)
    return y1 + slope * (xs - x1)


def _inverse_hs(w: pd.DataFrame, lows_idx: np.ndarray, cfg: dict[str, Any]) -> Optional[Pattern]:
    pc = _pcfg(cfg)
    tol = float(pc.get("tolerance_pct", 3.0))
    min_depth = float(pc.get("min_depth_pct", DEFAULT_MIN_DEPTH_PCT))
    close = w["Close"].to_numpy(dtype=float)
    high = w["High"].to_numpy(dtype=float)
    low = w["Low"].to_numpy(dtype=float)
    n = len(w)
    if len(lows_idx) < 3:
        return None
    for shift in range(0, min(3, len(lows_idx) - 2)):
        end = len(lows_idx) - shift
        ls, hd, rs = (int(x) for x in lows_idx[end - 3:end])
        l_ls, l_hd, l_rs = low[ls], low[hd], low[rs]
        shoulder_lo = min(l_ls, l_rs)
        if l_hd <= 0 or shoulder_lo <= 0:
            continue
        # Head clearly below both shoulders, shoulders roughly level.
        if l_hd >= shoulder_lo * (1 - 0.01):
            continue
        if abs(l_ls - l_rs) / shoulder_lo * 100.0 > 2 * tol:
            continue
        seg1 = high[ls:hd + 1]
        seg2 = high[hd:rs + 1]
        p1 = ls + int(np.argmax(seg1))
        p2 = hd + int(np.argmax(seg2))
        if p2 <= p1:
            continue
        neck = _line(p1, high[p1], p2, high[p2], n)
        neck_head = float(neck[hd])
        if (neck_head - l_hd) / neck_head * 100.0 < min_depth:
            continue
        # Right shoulder must stay under the neckline.
        if l_rs >= neck[rs]:
            continue
        status = _status(close, low, neck, rs, l_hd, cfg)
        if status is None:
            continue
        neck_now = float(neck[-1])
        conf = 0.8 if status == "completed" else 0.6
        points = [
            (_ts(w.index, ls), float(l_ls)),
            (_ts(w.index, p1), float(high[p1])),
            (_ts(w.index, hd), float(l_hd)),
            (_ts(w.index, p2), float(high[p2])),
            (_ts(w.index, rs), float(l_rs)),
        ]
        return Pattern(
            name="inverse_head_shoulders",
            label=LABELS["inverse_head_shoulders"],
            status=status,  # type: ignore[arg-type]
            confidence=conf,
            neckline=neck_now,
            target=float(neck_now + (neck_head - l_hd)),
            points=points,
            start=_ts(w.index, ls),
            end=_ts(w.index, n - 1),
        )
    return None


def _falling_wedge(
    w: pd.DataFrame, lows_idx: np.ndarray, highs_idx: np.ndarray, cfg: dict[str, Any]
) -> Optional[Pattern]:
    close = w["Close"].to_numpy(dtype=float)
    high = w["High"].to_numpy(dtype=float)
    low = w["Low"].to_numpy(dtype=float)
    n = len(w)
    if len(highs_idx) < 2 or len(lows_idx) < 2:
        return None
    hi_pts = highs_idx[-3:]
    lo_pts = lows_idx[-3:]
    start = int(min(hi_pts[0], lo_pts[0]))
    # Use only pivots belonging to the same structure (after `start`).
    hi_pts = hi_pts[hi_pts >= start]
    lo_pts = lo_pts[lo_pts >= start]
    if len(hi_pts) < 2 or len(lo_pts) < 2:
        return None
    sh, ih = np.polyfit(hi_pts.astype(float), high[hi_pts], 1)
    sl, il = np.polyfit(lo_pts.astype(float), low[lo_pts], 1)
    if not (sh < 0 and sl < 0 and sh < sl):
        return None
    xs = np.arange(n, dtype=float)
    upper = ih + sh * xs
    lower = il + sl * xs
    last_piv = int(max(hi_pts[-1], lo_pts[-1]))
    width_start = upper[start] - lower[start]
    width_end = upper[last_piv] - lower[last_piv]
    if width_start <= 0 or width_end <= 0 or width_end > 0.8 * width_start:
        return None
    # Price must have stayed (roughly) inside the wedge before breakout.
    tol_abs = 0.02 * width_start
    inside = close[start:last_piv + 1]
    if (inside > upper[start:last_piv + 1] + tol_abs).any():
        return None
    floor = float(low[lo_pts].min()) * (1 - float(_pcfg(cfg).get("tolerance_pct", 3.0)) / 100.0)
    status = _status(close, low, upper, last_piv, floor, cfg)
    if status is None:
        return None
    neck_now = float(upper[-1])
    target = float(high[hi_pts[0]])
    if target <= close[-1]:
        target = neck_now + float(width_start)
    conf = 0.7 if status == "completed" else 0.5
    points = sorted(
        [(_ts(w.index, i), float(high[i])) for i in hi_pts]
        + [(_ts(w.index, i), float(low[i])) for i in lo_pts],
        key=lambda p: p[0],
    )
    return Pattern(
        name="falling_wedge",
        label=LABELS["falling_wedge"],
        status=status,  # type: ignore[arg-type]
        confidence=conf,
        neckline=neck_now,
        target=target,
        points=points,
        start=_ts(w.index, start),
        end=_ts(w.index, n - 1),
    )


# ---------------------------------------------------------------- candlesticks
def _prior_decline(close: np.ndarray, e: int, lookback: int = 5) -> bool:
    """Short-term decline before the candle pattern ending at ``e``."""
    first = e - lookback
    if first < 0:
        return False
    ref = e - 1 if e - 1 > first else e
    return close[ref] < close[first]


def _candles(w: pd.DataFrame) -> list[Pattern]:
    o = w["Open"].to_numpy(dtype=float)
    h = w["High"].to_numpy(dtype=float)
    l = w["Low"].to_numpy(dtype=float)
    c = w["Close"].to_numpy(dtype=float)
    n = len(w)
    found: dict[str, Pattern] = {}

    def add(name: str, e: int, conf: float) -> None:
        if name in found:  # keep the most recent occurrence
            return
        found[name] = Pattern(
            name=name,
            label=LABELS[name],
            status="completed",
            confidence=conf,
            points=[(_ts(w.index, e), float(l[e]))],
            start=_ts(w.index, max(e - 2, 0)),
            end=_ts(w.index, e),
        )

    for e in range(n - 1, max(n - 4, 0), -1):  # last 3 bars, most recent first
        if e < 6 or not _prior_decline(c, e):
            continue
        rng = h[e] - l[e]
        body = abs(c[e] - o[e])
        if rng <= 0:
            continue
        lower_sh = min(o[e], c[e]) - l[e]
        upper_sh = h[e] - max(o[e], c[e])
        # Hammer
        if lower_sh >= 2 * body and lower_sh >= 0.55 * rng and upper_sh <= 0.15 * rng:
            add("hammer", e, 0.35)
        # Two-bar patterns
        o1, c1, h1, l1 = o[e - 1], c[e - 1], h[e - 1], l[e - 1]
        body1 = abs(c1 - o1)
        if c1 < o1 and c[e] > o[e]:
            if o[e] <= c1 and c[e] >= o1 and body > body1:
                add("bullish_engulfing", e, 0.45)
            elif o[e] < c1 and c[e] > (o1 + c1) / 2.0 and c[e] < o1 and body1 >= 0.5 * (h1 - l1):
                add("piercing", e, 0.4)
        # Morning star (3 bars)
        o2, c2 = o[e - 2], c[e - 2]
        body2 = abs(c2 - o2)
        rng2 = h[e - 2] - l[e - 2]
        if (
            c2 < o2
            and rng2 > 0
            and body2 >= 0.5 * rng2
            and body1 <= 0.5 * body2
            and c[e] > o[e]
            and c[e] > (o2 + c2) / 2.0
        ):
            add("morning_star", e, 0.5)
    return list(found.values())


# ------------------------------------------------------------------------- API
def detect_reversal_patterns(df: pd.DataFrame, cfg: dict[str, Any], timeframe: str) -> list[Pattern]:
    """Detect bullish reversal patterns on the last ``patterns.lookback`` bars.

    Returns patterns sorted by confidence (highest first).
    """
    pc = _pcfg(cfg)
    if df is None or len(df) < 10:
        return []
    lookback = int(_get_tf(pc.get("lookback"), timeframe, 120))
    order = int(_get_tf(pc.get("pivot_order"), timeframe, 5))
    w = df.iloc[-lookback:]
    lows_idx, _ = find_pivots(w["Low"], order)
    _, highs_idx = find_pivots(w["High"], order)

    out: list[Pattern] = []
    detectors: list[Callable[[], Optional[Pattern]]] = [
        lambda: _bottoms(w, lows_idx, 3, cfg),
        lambda: _bottoms(w, lows_idx, 2, cfg),
        lambda: _inverse_hs(w, lows_idx, cfg),
        lambda: _falling_wedge(w, lows_idx, highs_idx, cfg),
    ]
    for det in detectors:
        try:
            p = det()
        except (ValueError, np.linalg.LinAlgError, IndexError):
            p = None
        if p is not None:
            out.append(p)
    # A triple bottom also contains a double bottom: keep only the triple.
    names = {p.name for p in out}
    if "triple_bottom" in names:
        out = [p for p in out if p.name != "double_bottom"]
    out.extend(_candles(w))
    out.sort(key=lambda p: p.confidence, reverse=True)
    return out
