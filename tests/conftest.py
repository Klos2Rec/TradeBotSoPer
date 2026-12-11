"""Shared pytest fixtures (synthetic data only, no network)."""
from __future__ import annotations

import os
import sys
from datetime import date, timedelta
from pathlib import Path

os.environ.setdefault("MPLBACKEND", "Agg")

REPO_ROOT = Path(__file__).resolve().parent.parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

import numpy as np
import pandas as pd
import pytest

from scanner.config import load_config
from scanner.models import Divergence, Event, Instrument, Level, Pattern, Signal


@pytest.fixture
def base_config() -> dict:
    """Loaded copy of the repository's config.yaml."""
    return load_config(REPO_ROOT / "config.yaml")


@pytest.fixture
def sample_instrument() -> Instrument:
    return Instrument(
        ticker="AIR.PA",
        name="Airbus SE",
        index="cac40",
        region="europe",
        currency="EUR",
    )


@pytest.fixture
def sample_ohlcv() -> pd.DataFrame:
    """Synthetic 260-bar daily OHLCV DataFrame following the models.py contract."""
    dates = pd.bdate_range(end="2025-03-14", periods=260)
    rng = np.random.default_rng(42)
    trend = np.linspace(100.0, 145.0, len(dates))
    noise = rng.normal(0.0, 0.8, len(dates))
    close = np.maximum(trend + noise, 1.0)
    open_ = close * (1.0 + rng.normal(0.0, 0.004, len(dates)))
    high = np.maximum(open_, close) * (1.0 + np.abs(rng.normal(0.005, 0.003, len(dates))))
    low = np.minimum(open_, close) * (1.0 - np.abs(rng.normal(0.005, 0.003, len(dates))))
    volume = rng.integers(300_000, 900_000, size=len(dates)).astype(float)
    return pd.DataFrame(
        {"Open": open_, "High": high, "Low": low, "Close": close, "Volume": volume},
        index=dates,
    )


@pytest.fixture
def sample_signal(sample_instrument: Instrument) -> Signal:
    asof = pd.Timestamp("2025-03-14")
    return Signal(
        instrument=sample_instrument,
        timeframe="1d",
        asof=asof,
        close=145.20,
        score=82.5,
        passed=True,
        criteria={
            "trend_ma_order": True,
            "rsi_range": True,
            "momentum_cross": True,
            "liquidity": True,
            "volume_confirmation": True,
            "no_divergence": True,
            "reversal_pattern": True,
            "weekly_trend": True,
            "market_regime": True,
        },
        values={
            "sma30": 141.0,
            "sma50": 137.5,
            "sma200": 122.0,
            "rsi": 44.2,
            "mom": 1.35,
            "vol_ratio": 1.45,
            "value_avg": 65_000_000.0,
            "atr": 2.4,
            "bars_since_cross": 1.0,
        },
        patterns=[
            Pattern(
                name="double_bottom",
                label="Double creux",
                status="completed",
                confidence=0.82,
                neckline=144.0,
                target=152.0,
                points=[(pd.Timestamp("2025-02-20"), 136.0), (pd.Timestamp("2025-03-06"), 136.4)],
            )
        ],
        levels=[
            Level(price=136.0, kind="support", strength=3),
            Level(price=152.0, kind="resistance", strength=2),
        ],
        divergence=Divergence(bullish=False, bearish=False, details=[]),
        events=[Event(date=date(2025, 3, 28), kind="earnings", label="Résultats")],
        stop=135.5,
        target=152.0,
        risk_reward=0.70,
        warnings=[],
    )
