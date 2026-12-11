"""Key support / resistance and 52-week price levels (pure pandas / numpy)."""
from __future__ import annotations

from typing import Any

import numpy as np
import pandas as pd

from .models import Level
from .patterns import find_pivots


def _get_tf(value: Any, timeframe: str, default: Any) -> Any:
    if isinstance(value, dict):
        return value.get(timeframe, value.get("1d", default))
    return default if value is None else value


def _cluster_prices(prices: list[float], cluster_pct: float) -> list[tuple[float, int]]:
    """Group nearby price levels within ``cluster_pct`` percent.

    Returns a list of ``(mean_price, touches)``.
    """
    valid = sorted(p for p in prices if np.isfinite(p) and p > 0)
    if not valid:
        return []
    clusters: list[list[float]] = []
    for p in valid:
        if clusters:
            mean_c = sum(clusters[-1]) / len(clusters[-1])
            if abs(p - mean_c) / mean_c * 100.0 <= cluster_pct:
                clusters[-1].append(p)
                continue
        clusters.append([p])
    return [(float(np.mean(c)), len(c)) for c in clusters]


def key_levels(df: pd.DataFrame, cfg: dict[str, Any], timeframe: str) -> list[Level]:
    """Identify clustered support/resistance levels plus 52-week high/low.

    Keeps the ``levels.max_levels`` levels nearest to the last close,
    returned sorted by price ascending.
    """
    if df is None or len(df) < 2:
        return []

    lcfg = (cfg or {}).get("levels", {}) or {}
    pcfg = (cfg or {}).get("patterns", {}) or {}

    lookback = int(_get_tf(lcfg.get("lookback"), timeframe, 250 if timeframe == "1d" else 156))
    cluster_pct = float(lcfg.get("cluster_pct", 1.5))
    max_levels = int(lcfg.get("max_levels", 6))
    order = int(_get_tf(pcfg.get("pivot_order"), timeframe, 5 if timeframe == "1d" else 3))

    if max_levels <= 0:
        return []

    w = df.iloc[-lookback:]
    last_close = float(w["Close"].iloc[-1])
    if not np.isfinite(last_close) or last_close <= 0:
        return []

    lows_idx, _ = find_pivots(w["Low"], order)
    _, highs_idx = find_pivots(w["High"], order)

    low_vals = w["Low"].to_numpy(dtype=float)
    high_vals = w["High"].to_numpy(dtype=float)
    pivot_prices = [float(low_vals[i]) for i in lows_idx] + [float(high_vals[i]) for i in highs_idx]

    clustered = _cluster_prices(pivot_prices, cluster_pct)
    levels: list[Level] = []
    for price, touches in clustered:
        kind = "support" if price <= last_close else "resistance"
        levels.append(Level(price=price, kind=kind, strength=touches))

    # 52-week high / low (approx 252 daily bars or 52 weekly bars).
    bars_52w = 52 if timeframe == "1wk" else 252
    w52 = df.iloc[-bars_52w:]
    hi_52 = float(np.nanmax(w52["High"].to_numpy(dtype=float)))
    lo_52 = float(np.nanmin(w52["Low"].to_numpy(dtype=float)))

    def _add_52w(price: float, kind: str) -> None:
        if not np.isfinite(price) or price <= 0:
            return
        strength = 1
        kept: list[Level] = []
        for lv in levels:
            if lv.kind in ("support", "resistance") and abs(lv.price - price) / price * 100.0 <= cluster_pct:
                strength = max(strength, lv.strength + 1)
            else:
                kept.append(lv)
        levels[:] = kept
        levels.append(Level(price=price, kind=kind, strength=strength))  # type: ignore[arg-type]

    _add_52w(hi_52, "high_52w")
    if np.isfinite(lo_52) and (not np.isfinite(hi_52) or abs(hi_52 - lo_52) / max(hi_52, 1e-9) > 1e-6):
        _add_52w(lo_52, "low_52w")

    # Keep max_levels nearest to last_close, then sort ascending by price.
    levels.sort(key=lambda lv: (abs(lv.price - last_close), -lv.strength))
    selected = levels[:max_levels]
    selected.sort(key=lambda lv: lv.price)
    return selected
