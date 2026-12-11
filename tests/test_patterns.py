"""Unit tests for scanner.patterns (synthetic data only)."""
from __future__ import annotations

import numpy as np
import pandas as pd

from scanner.patterns import detect_reversal_patterns, find_pivots

CFG = {
    "patterns": {
        "pivot_order": {"1d": 3, "1wk": 2},
        "lookback": {"1d": 120, "1wk": 104},
        "forming_tolerance_pct": 3.0,
        "completed_max_bars": 5,
        "tolerance_pct": 3.0,
    }
}


def _df_from_closes(closes: list[float] | np.ndarray, spread: float = 0.5) -> pd.DataFrame:
    c = np.asarray(closes, dtype=float)
    n = len(c)
    idx = pd.date_range("2024-01-02", periods=n, freq="B")
    return pd.DataFrame(
        {
            "Open": c,
            "High": c + spread,
            "Low": c - spread,
            "Close": c,
            "Volume": np.full(n, 10000.0),
        },
        index=idx,
    )


def test_find_pivots_basic() -> None:
    s = pd.Series([10.0, 9.0, 8.0, 5.0, 8.0, 9.0, 10.0, 12.0, 15.0, 12.0, 10.0, 9.0, 8.0])
    lows, highs = find_pivots(s, order=2)
    assert list(lows) == [3]
    assert list(highs) == [8]


def test_double_bottom_completed_and_forming() -> None:
    seg1 = np.linspace(110.0, 90.0, 11)   # trough 1 at idx 10
    seg2 = np.linspace(92.0, 105.0, 10)   # neckline peak at idx 20
    seg3 = np.linspace(103.0, 90.5, 10)   # trough 2 at idx 30

    # Completed: breaks above neckline (105.5) on the last bar.
    completed_closes = np.concatenate([seg1, seg2, seg3, np.linspace(93.0, 107.0, 9)])
    pats = detect_reversal_patterns(_df_from_closes(completed_closes), CFG, "1d")
    db = [p for p in pats if p.name == "double_bottom"]
    assert len(db) == 1
    assert db[0].status == "completed"
    assert db[0].label == "Double creux"
    assert db[0].neckline is not None and 105.0 <= db[0].neckline <= 106.0
    assert db[0].target is not None and db[0].target > db[0].neckline
    assert len(db[0].points) >= 3

    # Forming: stops at 104.0 (1.4% below neckline 105.5, within 3%).
    forming_closes = np.concatenate([seg1, seg2, seg3, np.linspace(93.0, 104.0, 9)])
    pats_f = detect_reversal_patterns(_df_from_closes(forming_closes), CFG, "1d")
    db_f = [p for p in pats_f if p.name == "double_bottom"]
    assert len(db_f) == 1
    assert db_f[0].status == "forming"


def test_triple_bottom_completed() -> None:
    closes = np.concatenate(
        [
            np.linspace(110.0, 90.0, 9),   # trough 1 at idx 8
            np.linspace(92.5, 105.0, 6),   # peak 1 at idx 14
            np.linspace(102.5, 90.5, 6),   # trough 2 at idx 20
            np.linspace(93.0, 105.0, 6),   # peak 2 at idx 26
            np.linspace(102.5, 90.2, 6),   # trough 3 at idx 32
            np.linspace(93.0, 107.0, 8),   # breakout at idx 40
        ]
    )
    pats = detect_reversal_patterns(_df_from_closes(closes), CFG, "1d")
    names = [p.name for p in pats]
    assert "triple_bottom" in names
    assert "double_bottom" not in names  # suppressed when triple bottom is present
    tb = next(p for p in pats if p.name == "triple_bottom")
    assert tb.status == "completed"
    assert tb.label == "Triple creux"


def test_inverse_head_and_shoulders_completed() -> None:
    closes = np.concatenate(
        [
            np.linspace(110.0, 95.0, 9),   # left shoulder at idx 8
            np.linspace(97.0, 105.0, 6),   # peak 1 at idx 14
            np.linspace(102.0, 85.0, 7),   # head at idx 21
            np.linspace(88.0, 105.0, 7),   # peak 2 at idx 28
            np.linspace(103.0, 95.5, 6),   # right shoulder at idx 34
            np.linspace(97.5, 107.0, 7),   # breakout at idx 41
        ]
    )
    pats = detect_reversal_patterns(_df_from_closes(closes), CFG, "1d")
    ihs = [p for p in pats if p.name == "inverse_head_shoulders"]
    assert len(ihs) == 1
    assert ihs[0].status == "completed"
    assert ihs[0].target is not None and ihs[0].target > 120.0


def test_candlestick_hammer_and_engulfing() -> None:
    # Prior decline over 20 bars
    decline = np.linspace(120.0, 101.0, 20)

    # Hammer on last bar
    df_h = _df_from_closes(np.append(decline, 100.8), spread=0.3)
    df_h.iloc[-1, df_h.columns.get_loc("Open")] = 100.5
    df_h.iloc[-1, df_h.columns.get_loc("Close")] = 100.8
    df_h.iloc[-1, df_h.columns.get_loc("High")] = 100.9
    df_h.iloc[-1, df_h.columns.get_loc("Low")] = 97.0
    pats_h = detect_reversal_patterns(df_h, CFG, "1d")
    assert any(p.name == "hammer" and p.status == "completed" for p in pats_h)

    # Bullish engulfing on last bar
    df_e = _df_from_closes(np.append(decline, 103.0), spread=0.2)
    df_e.iloc[-2, df_e.columns.get_loc("Open")] = 102.0
    df_e.iloc[-2, df_e.columns.get_loc("Close")] = 100.0
    df_e.iloc[-2, df_e.columns.get_loc("High")] = 102.2
    df_e.iloc[-2, df_e.columns.get_loc("Low")] = 99.8
    df_e.iloc[-1, df_e.columns.get_loc("Open")] = 99.5
    df_e.iloc[-1, df_e.columns.get_loc("Close")] = 103.0
    df_e.iloc[-1, df_e.columns.get_loc("High")] = 103.2
    df_e.iloc[-1, df_e.columns.get_loc("Low")] = 99.4
    pats_e = detect_reversal_patterns(df_e, CFG, "1d")
    assert any(p.name == "bullish_engulfing" and p.status == "completed" for p in pats_e)
