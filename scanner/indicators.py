"""Technical indicators (pure pandas / numpy, no I/O).

All functions take an OHLCV DataFrame following the contract in
``scanner/models.py`` (columns ``Open, High, Low, Close, Volume``).
"""
from __future__ import annotations

from typing import Any, Optional

import numpy as np
import pandas as pd


def _ind_cfg(cfg: dict[str, Any] | None) -> dict[str, Any]:
    return (cfg or {}).get("indicators", {}) or {}


def sma(series: pd.Series, period: int) -> pd.Series:
    """Simple moving average (NaN until ``period`` values are available)."""
    return series.rolling(window=int(period), min_periods=int(period)).mean()


def rsi(close: pd.Series, period: int = 14) -> pd.Series:
    """Wilder RSI (EWM with alpha = 1/period, adjust=False).

    Returns 100 when there are only gains, 50 when the price is flat.
    """
    close = close.astype(float)
    delta = close.diff()
    gain = delta.clip(lower=0.0)
    loss = (-delta).clip(lower=0.0)
    alpha = 1.0 / float(period)
    avg_gain = gain.ewm(alpha=alpha, adjust=False, min_periods=period).mean()
    avg_loss = loss.ewm(alpha=alpha, adjust=False, min_periods=period).mean()
    with np.errstate(divide="ignore", invalid="ignore"):
        rs = avg_gain / avg_loss
        out = 100.0 - 100.0 / (1.0 + rs)
    # Only gains -> 100 ; flat (no gain, no loss) -> 50.
    out = out.where(~((avg_loss == 0) & (avg_gain > 0)), 100.0)
    out = out.where(~((avg_loss == 0) & (avg_gain == 0)), 50.0)
    return out


def momentum(close: pd.Series, period: int = 10) -> pd.Series:
    """Momentum = close - close[period bars ago]."""
    return close - close.shift(int(period))


def true_range(df: pd.DataFrame) -> pd.Series:
    prev_close = df["Close"].shift(1)
    ranges = pd.concat(
        [
            df["High"] - df["Low"],
            (df["High"] - prev_close).abs(),
            (df["Low"] - prev_close).abs(),
        ],
        axis=1,
    )
    return ranges.max(axis=1, skipna=True)


def atr(df: pd.DataFrame, period: int = 14) -> pd.Series:
    """Wilder Average True Range."""
    tr = true_range(df)
    return tr.ewm(alpha=1.0 / float(period), adjust=False, min_periods=period).mean()


def add_indicators(df: pd.DataFrame, cfg: dict[str, Any], timeframe: str) -> pd.DataFrame:
    """Return a copy of ``df`` with indicator columns added.

    Columns: ``sma<n>`` for each n in ``indicators.sma``, ``rsi``, ``mom``,
    ``atr``, ``vol_avg``, ``value_avg`` (mean of Close*Volume), ``vol_ratio``.
    """
    ic = _ind_cfg(cfg)
    out = df.copy()
    close = out["Close"].astype(float)
    volume = out["Volume"].astype(float) if "Volume" in out.columns else pd.Series(0.0, index=out.index)

    for n in ic.get("sma", [30, 50, 200]):
        out[f"sma{int(n)}"] = sma(close, int(n))

    out["rsi"] = rsi(close, int(ic.get("rsi_period", 14)))
    out["mom"] = momentum(close, int(ic.get("momentum_period", 10)))
    out["atr"] = atr(out, int(ic.get("atr_period", 14)))

    vol_cfg = ic.get("volume_avg", {}) or {}
    if isinstance(vol_cfg, dict):
        win = int(vol_cfg.get(timeframe, vol_cfg.get("1d", 20)))
    else:
        win = int(vol_cfg)
    win = max(win, 1)
    out["vol_avg"] = volume.rolling(window=win, min_periods=win).mean()
    out["value_avg"] = (close * volume).rolling(window=win, min_periods=win).mean()
    with np.errstate(divide="ignore", invalid="ignore"):
        ratio = volume / out["vol_avg"]
    out["vol_ratio"] = ratio.replace([np.inf, -np.inf], np.nan)
    return out


def bars_since_mom_cross(df: pd.DataFrame) -> Optional[int]:
    """Bars elapsed since momentum crossed from <= 0 to > 0.

    0 means the cross happened on the last bar. Returns ``None`` when the
    current momentum is <= 0 (or NaN), or when no cross is visible in the data.
    """
    if "mom" not in df.columns or len(df) == 0:
        return None
    mom = df["mom"].to_numpy(dtype=float)
    n = len(mom)
    last = mom[-1]
    if np.isnan(last) or last <= 0:
        return None
    i = n - 1
    while i > 0 and not np.isnan(mom[i - 1]) and mom[i - 1] > 0:
        i -= 1
    # mom[i] > 0 here; a cross needs a valid previous value <= 0.
    if i == 0 or np.isnan(mom[i - 1]):
        return None
    return int(n - 1 - i)
