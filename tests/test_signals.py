"""Unit and integration tests for scanner.signals and scanner.levels (synthetic data only)."""
from __future__ import annotations

import copy
from datetime import timedelta

import numpy as np
import pandas as pd
import pytest

from scanner.levels import key_levels
from scanner.models import Event, Instrument
from scanner.signals import evaluate

BASE_CFG = {
    "indicators": {
        "sma": [30, 50, 200],
        "rsi_period": 14,
        "momentum_period": 10,
        "atr_period": 14,
        "volume_avg": {"1d": 20, "1wk": 10},
    },
    "criteria": {
        "trend_ma_order": {"required": True, "weight": 20},
        "rsi_range": {"required": True, "weight": 15, "min": 30, "max": 50},
        "momentum_cross": {"required": True, "weight": 15, "max_bars_since_cross": 3},
        "liquidity": {"required": True, "weight": 10},
        "volume_confirmation": {"required": False, "weight": 10, "ratio": {"1d": 1.2, "1wk": 1.0}},
        "no_divergence": {"required": True, "weight": 10, "lookback": 60},
        "reversal_pattern": {"required": True, "weight": 15},
        "weekly_trend": {"required": False, "weight": 5},
        "market_regime": {"required": False, "weight": 0},
    },
    "min_score": 60,
    "liquidity_min_value": {
        "europe": 2_000_000,
        "usa": 10_000_000,
        "asia": 2_000_000,
    },
    "earnings_warning_days": 5,
    "earnings_exclude": False,
    "patterns": {
        "pivot_order": {"1d": 3, "1wk": 2},
        "lookback": {"1d": 120, "1wk": 104},
        "forming_tolerance_pct": 3.0,
        "completed_max_bars": 5,
        "tolerance_pct": 3.0,
    },
    "levels": {
        "lookback": {"1d": 250, "1wk": 156},
        "cluster_pct": 1.5,
        "max_levels": 6,
    },
    "risk": {"atr_stop_mult": 2.0},
}

EUR_INST = Instrument(ticker="AIR.PA", name="Airbus", index="cac40", region="europe", currency="EUR")


def _make_df(closes: np.ndarray, volume: float | np.ndarray = 50_000.0, spread: float = 0.5) -> pd.DataFrame:
    c = np.asarray(closes, dtype=float)
    n = len(c)
    v = np.full(n, volume, dtype=float) if np.isscalar(volume) else np.asarray(volume, dtype=float)
    idx = pd.date_range("2023-01-02", periods=n, freq="B")
    return pd.DataFrame(
        {
            "Open": c,
            "High": c + spread,
            "Low": c - spread,
            "Close": c,
            "Volume": v,
        },
        index=idx,
    )


def _uptrend_pullback_double_bottom(volume_spike: bool = True) -> pd.DataFrame:
    """241-bar series: steady uptrend + shallow pullback + completed double bottom."""
    uptrend = np.linspace(40.0, 160.0, 220)
    db = np.concatenate(
        [
            np.linspace(159.0, 148.0, 5),   # trough 1 at idx 224
            np.linspace(150.0, 155.0, 4),   # neckline at idx 228
            np.linspace(153.0, 148.2, 5),   # trough 2 at idx 233
            np.linspace(149.5, 156.5, 7),   # breakout at idx 240
        ]
    )
    closes = np.concatenate([uptrend, db])
    vols = np.full(len(closes), 50_000.0)
    if volume_spike:
        vols[-2:] = 100_000.0  # 2x volume on momentum cross & breakout
    return _make_df(closes, volume=vols)


def test_evaluate_insufficient_data_returns_none() -> None:
    short_df = _make_df(np.linspace(100.0, 120.0, 50))
    assert evaluate(EUR_INST, short_df, "1d", BASE_CFG) is None


def test_evaluate_uptrend_pullback_double_bottom() -> None:
    df = _uptrend_pullback_double_bottom(volume_spike=True)
    sig = evaluate(EUR_INST, df, "1d", BASE_CFG)
    assert sig is not None

    # All configured criteria keys must be present.
    assert set(sig.criteria.keys()) == set(BASE_CFG["criteria"].keys())
    assert sig.criteria["trend_ma_order"] is True
    assert sig.criteria["momentum_cross"] is True
    assert sig.criteria["reversal_pattern"] is True
    assert sig.criteria["liquidity"] is True
    assert sig.criteria["volume_confirmation"] is True
    assert sig.criteria["no_divergence"] is True
    assert sig.criteria["rsi_range"] is (30.0 <= sig.values["rsi"] <= 50.0)

    assert any(p.name == "double_bottom" and p.status == "completed" for p in sig.patterns)
    assert 0.0 <= sig.score <= 100.0
    assert sig.values["bars_since_cross"] == pytest.approx(1.0)
    assert sig.stop is not None and sig.stop < sig.close
    assert sig.target is not None and sig.target > sig.close
    assert sig.risk_reward is not None and sig.risk_reward > 0
    assert len(sig.levels) > 0

    # With RSI window wide enough to include the rebound RSI, the signal passes.
    cfg_pass = copy.deepcopy(BASE_CFG)
    cfg_pass["criteria"]["rsi_range"]["max"] = 80
    sig_pass = evaluate(EUR_INST, df, "1d", cfg_pass)
    assert sig_pass is not None
    assert sig_pass.passed is True
    assert sig_pass.score >= cfg_pass["min_score"]


def test_criterion_trend_ma_order_and_rsi_range() -> None:
    # Pure downtrend: SMA200 > SMA50 > SMA30 -> trend_ma_order False
    down_df = _make_df(np.linspace(200.0, 100.0, 230))
    sig_down = evaluate(EUR_INST, down_df, "1d", BASE_CFG)
    assert sig_down is not None
    assert sig_down.criteria["trend_ma_order"] is False
    assert sig_down.criteria["rsi_range"] is False  # RSI ~ 0 < 30

    # Pure uptrend: RSI ~ 100 > 50 -> rsi_range False
    up_df = _make_df(np.linspace(100.0, 200.0, 230))
    sig_up = evaluate(EUR_INST, up_df, "1d", BASE_CFG)
    assert sig_up is not None
    assert sig_up.criteria["trend_ma_order"] is True
    assert sig_up.criteria["rsi_range"] is False

    # Flat price -> RSI = 50.0 -> rsi_range True (boundary inclusive)
    flat_df = _make_df(np.full(230, 100.0))
    sig_flat = evaluate(EUR_INST, flat_df, "1d", BASE_CFG)
    assert sig_flat is not None
    assert sig_flat.values["rsi"] == pytest.approx(50.0)
    assert sig_flat.criteria["rsi_range"] is True


def test_criterion_liquidity_fx_and_london_pence() -> None:
    closes = np.linspace(100.0, 120.0, 230)

    # Low volume EUR stock: 120 * 5_000 = 600_000 < 2_000_000
    sig_low = evaluate(EUR_INST, _make_df(closes, volume=5_000.0), "1d", BASE_CFG)
    assert sig_low is not None and sig_low.criteria["liquidity"] is False

    # London .L stock quoted in pence (1000p = £10):
    # 1000 * 30_000 = 30_000_000 GBp -> 351_000 EUR < 2_000_000 -> False
    uk_inst = Instrument(ticker="AZN.L", name="AstraZeneca", index="ftse100", region="europe", currency="GBp")
    uk_closes = np.full(230, 1000.0)
    sig_uk_low = evaluate(uk_inst, _make_df(uk_closes, volume=30_000.0), "1d", BASE_CFG)
    assert sig_uk_low is not None and sig_uk_low.criteria["liquidity"] is False

    # 1000 * 300_000 = 300_000_000 GBp -> 3_510_000 EUR >= 2_000_000 -> True
    sig_uk_ok = evaluate(uk_inst, _make_df(uk_closes, volume=300_000.0), "1d", BASE_CFG)
    assert sig_uk_ok is not None and sig_uk_ok.criteria["liquidity"] is True


def test_criterion_volume_confirmation() -> None:
    df_no_spike = _uptrend_pullback_double_bottom(volume_spike=False)
    sig = evaluate(EUR_INST, df_no_spike, "1d", BASE_CFG)
    assert sig is not None
    assert sig.criteria["volume_confirmation"] is False


def test_criterion_weekly_trend() -> None:
    df = _uptrend_pullback_double_bottom()
    weekly_up = _make_df(np.linspace(50.0, 150.0, 80))
    weekly_down = _make_df(np.linspace(150.0, 50.0, 80))

    sig_up = evaluate(EUR_INST, df, "1d", BASE_CFG, weekly_df=weekly_up)
    assert sig_up is not None and sig_up.criteria["weekly_trend"] is True

    sig_down = evaluate(EUR_INST, df, "1d", BASE_CFG, weekly_df=weekly_down)
    assert sig_down is not None and sig_down.criteria["weekly_trend"] is False

    # Not applicable on weekly timeframe -> always True
    sig_wk = evaluate(EUR_INST, df, "1wk", BASE_CFG, weekly_df=weekly_down)
    assert sig_wk is not None and sig_wk.criteria["weekly_trend"] is True


def test_criterion_market_regime_and_earnings() -> None:
    df = _uptrend_pullback_double_bottom()
    asof_date = df.index[-1].date()

    mkt_up = _make_df(np.linspace(100.0, 200.0, 220))
    mkt_down = _make_df(np.linspace(200.0, 100.0, 220))

    sig_bull = evaluate(EUR_INST, df, "1d", BASE_CFG, market_df=mkt_up)
    assert sig_bull is not None and sig_bull.criteria["market_regime"] is True
    assert not any("MM200" in w for w in sig_bull.warnings)

    sig_bear = evaluate(EUR_INST, df, "1d", BASE_CFG, market_df=mkt_down)
    assert sig_bear is not None and sig_bear.criteria["market_regime"] is False
    assert any("MM200" in w for w in sig_bear.warnings)

    # Earnings within 3 days -> warning, and exclusion only when earnings_exclude=True
    ev_soon = [Event(date=asof_date + timedelta(days=3), kind="earnings", label="Résultats")]
    cfg_pass = copy.deepcopy(BASE_CFG)
    cfg_pass["criteria"]["rsi_range"]["max"] = 80
    sig_warn = evaluate(EUR_INST, df, "1d", cfg_pass, events=ev_soon)
    assert sig_warn is not None
    assert sig_warn.passed is True
    assert any("3 jours" in w for w in sig_warn.warnings)

    cfg_excl = copy.deepcopy(cfg_pass)
    cfg_excl["earnings_exclude"] = True
    sig_excl = evaluate(EUR_INST, df, "1d", cfg_excl, events=ev_soon)
    assert sig_excl is not None
    assert sig_excl.passed is False

    # Earnings far away (20 days) -> no warning
    ev_far = [Event(date=asof_date + timedelta(days=20), kind="earnings", label="Résultats")]
    sig_far = evaluate(EUR_INST, df, "1d", cfg_pass, events=ev_far)
    assert sig_far is not None
    assert not any("Résultats" in w for w in sig_far.warnings)


def test_key_levels_clustering_and_52w() -> None:
    # Oscillating wave between 90 and 110 -> repeated pivots at ~90 and ~110
    x = np.linspace(0.0, 10.0 * np.pi, 180)
    closes = 100.0 + 10.0 * np.sin(x)
    df = _make_df(closes, spread=0.5)
    lvls = key_levels(df, BASE_CFG, "1d")

    assert 1 <= len(lvls) <= BASE_CFG["levels"]["max_levels"]
    prices = [lv.price for lv in lvls]
    assert prices == sorted(prices)
    kinds = {lv.kind for lv in lvls}
    assert "high_52w" in kinds
    assert "low_52w" in kinds
    assert all(lv.strength >= 1 for lv in lvls)
