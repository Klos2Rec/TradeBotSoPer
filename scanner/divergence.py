"""Price / RSI divergence detection (pure pandas / numpy).

Pivots are taken on price (High for tops, Low for bottoms) within the last
``criteria.no_divergence.lookback`` bars; the RSI value at those pivot bars
is compared between the last two pivots:

* bearish divergence: price higher high, RSI lower high;
* bullish divergence: price lower low, RSI higher low.
"""
from __future__ import annotations

from typing import Any

import numpy as np
import pandas as pd

from .indicators import rsi as rsi_func
from .models import Divergence
from .patterns import find_pivots

DEFAULT_MIN_RSI_DELTA = 1.0  # RSI points needed to call a divergence


def _fmt_date(ts: Any) -> str:
    try:
        return pd.Timestamp(ts).strftime("%d/%m/%Y")
    except (ValueError, TypeError):
        return str(ts)


def detect_divergences(df: pd.DataFrame, cfg: dict[str, Any], timeframe: str) -> Divergence:
    """Detect bullish / bearish RSI divergences on the recent bars."""
    result = Divergence()
    if df is None or len(df) < 20:
        return result
    crit = ((cfg or {}).get("criteria", {}) or {}).get("no_divergence", {}) or {}
    lookback = int(crit.get("lookback", 60))
    min_delta = float(crit.get("min_rsi_delta", DEFAULT_MIN_RSI_DELTA))
    pivot_cfg = ((cfg or {}).get("patterns", {}) or {}).get("pivot_order", {})
    if isinstance(pivot_cfg, dict):
        order = int(pivot_cfg.get(timeframe, pivot_cfg.get("1d", 5)))
    else:
        order = int(pivot_cfg or 5)

    if "rsi" in df.columns:
        rsi_full = df["rsi"].astype(float)
    else:
        period = int(((cfg or {}).get("indicators", {}) or {}).get("rsi_period", 14))
        rsi_full = rsi_func(df["Close"].astype(float), period)

    w = df.iloc[-lookback:]
    r = rsi_full.iloc[-lookback:].to_numpy(dtype=float)
    high = w["High"].to_numpy(dtype=float)
    low = w["Low"].to_numpy(dtype=float)
    _, highs_idx = find_pivots(high, order)
    lows_idx, _ = find_pivots(low, order)

    # Bearish: higher high in price, lower high in RSI.
    if len(highs_idx) >= 2:
        a, b = int(highs_idx[-2]), int(highs_idx[-1])
        if np.isfinite(r[a]) and np.isfinite(r[b]) and high[b] > high[a] and r[b] < r[a] - min_delta:
            result.bearish = True
            result.details.append(
                "Divergence baissière : plus haut du cours plus élevé "
                f"({high[a]:.2f} le {_fmt_date(w.index[a])} → {high[b]:.2f} le {_fmt_date(w.index[b])}) "
                f"mais RSI plus bas ({r[a]:.1f} → {r[b]:.1f})"
            )

    # Bullish: lower low in price, higher low in RSI.
    if len(lows_idx) >= 2:
        a, b = int(lows_idx[-2]), int(lows_idx[-1])
        if np.isfinite(r[a]) and np.isfinite(r[b]) and low[b] < low[a] and r[b] > r[a] + min_delta:
            result.bullish = True
            result.details.append(
                "Divergence haussière : plus bas du cours plus bas "
                f"({low[a]:.2f} le {_fmt_date(w.index[a])} → {low[b]:.2f} le {_fmt_date(w.index[b])}) "
                f"mais RSI plus haut ({r[a]:.1f} → {r[b]:.1f})"
            )
    return result
