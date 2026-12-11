"""Unit tests for scanner.indicators (synthetic data only)."""
from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from scanner.indicators import add_indicators, atr, bars_since_mom_cross, momentum, rsi, sma

BASE_CFG = {
    "indicators": {
        "sma": [30, 50, 200],
        "rsi_period": 14,
        "momentum_period": 10,
        "atr_period": 14,
        "volume_avg": {"1d": 20, "1wk": 10},
    }
}


def _make_ohlcv(closes: list[float] | np.ndarray, volumes: list[float] | np.ndarray | None = None) -> pd.DataFrame:
    c = np.asarray(closes, dtype=float)
    n = len(c)
    v = np.full(n, 1000.0) if volumes is None else np.asarray(volumes, dtype=float)
    idx = pd.date_range("2024-01-02", periods=n, freq="B")
    return pd.DataFrame(
        {
            "Open": c,
            "High": c + 1.0,
            "Low": c - 1.0,
            "Close": c,
            "Volume": v,
        },
        index=idx,
    )


def test_add_indicators_columns_and_immutability() -> None:
    df = _make_ohlcv(np.linspace(100.0, 150.0, 210))
    orig_cols = list(df.columns)
    out = add_indicators(df, BASE_CFG, "1d")

    assert list(df.columns) == orig_cols  # input not mutated
    for col in ("sma30", "sma50", "sma200", "rsi", "mom", "atr", "vol_avg", "value_avg", "vol_ratio"):
        assert col in out.columns
    assert np.isnan(out["sma200"].iloc[198])
    assert np.isfinite(out["sma200"].iloc[199])


def test_sma_values() -> None:
    s = pd.Series([100.0] * 40)
    res = sma(s, 30)
    assert np.isnan(res.iloc[28])
    assert res.iloc[29] == pytest.approx(100.0)
    assert res.iloc[-1] == pytest.approx(100.0)


def test_rsi_extremes_and_flat() -> None:
    up = pd.Series(np.arange(100.0, 140.0))
    down = pd.Series(np.arange(140.0, 100.0, -1.0))
    flat = pd.Series([100.0] * 40)

    assert rsi(up, 14).iloc[-1] == pytest.approx(100.0)
    assert rsi(down, 14).iloc[-1] == pytest.approx(0.0)
    assert rsi(flat, 14).iloc[-1] == pytest.approx(50.0)


def test_momentum_and_atr() -> None:
    closes = np.arange(1.0, 41.0)
    m = momentum(pd.Series(closes), 10)
    assert np.isnan(m.iloc[9])
    assert m.iloc[10] == pytest.approx(10.0)
    assert m.iloc[-1] == pytest.approx(10.0)

    # Constant Close=100, High=101, Low=99 -> TR = 2.0 on every bar.
    df = _make_ohlcv([100.0] * 40)
    assert atr(df, 14).iloc[-1] == pytest.approx(2.0)


def test_volume_and_value_avg() -> None:
    closes = [50.0] * 25
    vols = [1000.0] * 24 + [2000.0]
    df = _make_ohlcv(closes, vols)
    out = add_indicators(df, BASE_CFG, "1d")

    expected_vol_avg = (19 * 1000.0 + 2000.0) / 20.0
    assert out["vol_avg"].iloc[-1] == pytest.approx(expected_vol_avg)
    assert out["value_avg"].iloc[-1] == pytest.approx(50.0 * expected_vol_avg)
    assert out["vol_ratio"].iloc[-1] == pytest.approx(2000.0 / expected_vol_avg)

    # Weekly uses window=10 from BASE_CFG
    out_wk = add_indicators(df, BASE_CFG, "1wk")
    expected_wk_avg = (9 * 1000.0 + 2000.0) / 10.0
    assert out_wk["vol_avg"].iloc[-1] == pytest.approx(expected_wk_avg)


@pytest.mark.parametrize(
    ("mom_values", "expected"),
    [
        ([-2.0, -1.0, 0.0, 1.0], 0),
        ([-2.0, -1.0, 1.0, 2.0, 3.0], 2),
        ([-1.0, 0.0, 0.5, 1.0], 1),
        ([-2.0, -1.0, 1.0, -0.5], None),
        ([1.0, 2.0, 3.0, 4.0], None),
        ([np.nan, 1.0, 2.0], None),
        ([], None),
    ],
)
def test_bars_since_mom_cross(mom_values: list[float], expected: int | None) -> None:
    df = pd.DataFrame({"mom": mom_values})
    assert bars_since_mom_cross(df) == expected
