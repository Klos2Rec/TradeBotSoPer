"""Unit tests for scanner.divergence (synthetic data only)."""
from __future__ import annotations

import numpy as np
import pandas as pd

from scanner.divergence import detect_divergences

CFG = {
    "criteria": {"no_divergence": {"lookback": 60}},
    "patterns": {"pivot_order": {"1d": 3, "1wk": 2}},
    "indicators": {"rsi_period": 14},
}


def _base_df(n: int = 50, include_rsi: bool = True) -> pd.DataFrame:
    idx = pd.date_range("2024-01-02", periods=n, freq="B")
    data = {
        "Open": np.full(n, 100.0),
        "High": np.full(n, 101.0),
        "Low": np.full(n, 99.0),
        "Close": np.full(n, 100.0),
        "Volume": np.full(n, 10000.0),
    }
    if include_rsi:
        data["rsi"] = np.full(n, 50.0)
    return pd.DataFrame(data, index=idx)


def test_bearish_divergence_detected() -> None:
    df = _base_df(50)
    # Two clear pivot highs (order=3): price higher high, RSI lower high.
    df.iloc[15, df.columns.get_loc("High")] = 115.0
    df.iloc[15, df.columns.get_loc("rsi")] = 75.0
    df.iloc[35, df.columns.get_loc("High")] = 122.0
    df.iloc[35, df.columns.get_loc("rsi")] = 62.0

    div = detect_divergences(df, CFG, "1d")
    assert div.bearish is True
    assert div.bullish is False
    assert any("baissière" in d.lower() for d in div.details)


def test_bullish_divergence_detected() -> None:
    df = _base_df(50)
    # Two clear pivot lows (order=3): price lower low, RSI higher low.
    df.iloc[15, df.columns.get_loc("Low")] = 85.0
    df.iloc[15, df.columns.get_loc("rsi")] = 25.0
    df.iloc[35, df.columns.get_loc("Low")] = 80.0
    df.iloc[35, df.columns.get_loc("rsi")] = 38.0

    div = detect_divergences(df, CFG, "1d")
    assert div.bullish is True
    assert div.bearish is False
    assert any("haussière" in d.lower() for d in div.details)


def test_no_divergence_when_price_and_rsi_confirm() -> None:
    df = _base_df(50)
    # Higher high + higher RSI (no bearish divergence)
    df.iloc[15, df.columns.get_loc("High")] = 115.0
    df.iloc[15, df.columns.get_loc("rsi")] = 65.0
    df.iloc[35, df.columns.get_loc("High")] = 122.0
    df.iloc[35, df.columns.get_loc("rsi")] = 75.0
    # Lower low + lower RSI (no bullish divergence)
    df.iloc[22, df.columns.get_loc("Low")] = 90.0
    df.iloc[22, df.columns.get_loc("rsi")] = 40.0
    df.iloc[42, df.columns.get_loc("Low")] = 84.0
    df.iloc[42, df.columns.get_loc("rsi")] = 28.0

    div = detect_divergences(df, CFG, "1d")
    assert div.bullish is False
    assert div.bearish is False
    assert div.details == []


def test_short_df_and_computed_rsi() -> None:
    short = _base_df(10, include_rsi=False)
    div_short = detect_divergences(short, CFG, "1d")
    assert div_short.bullish is False
    assert div_short.bearish is False

    # Monotonic series without precomputed 'rsi' column -> no pivots, no crash.
    idx = pd.date_range("2024-01-02", periods=50, freq="B")
    c = np.linspace(100.0, 150.0, 50)
    mono = pd.DataFrame(
        {"Open": c, "High": c + 0.5, "Low": c - 0.5, "Close": c, "Volume": np.full(50, 1000.0)},
        index=idx,
    )
    div_mono = detect_divergences(mono, CFG, "1d")
    assert div_mono.bullish is False
    assert div_mono.bearish is False
