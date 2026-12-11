"""Shared data contracts for the scanner. OWNED BY THE COORDINATOR.

Every module exchanges data through these types. Do not change field names
without asking the coordinator on the swarm board.

Conventions
-----------
* OHLCV DataFrame: tz-naive ``DatetimeIndex`` sorted ascending, columns exactly
  ``Open, High, Low, Close, Volume`` (float). One DataFrame per ticker.
* ``timeframe`` is ``"1d"`` (daily) or ``"1wk"`` (weekly).
* ``region`` is ``"europe"``, ``"usa"`` or ``"asia"``.
* Dates are ``pandas.Timestamp`` (tz-naive) or ``datetime.date`` for events.
"""
from __future__ import annotations

from dataclasses import dataclass, field, asdict
from datetime import date
from typing import Any, Literal, Optional

import pandas as pd

Timeframe = Literal["1d", "1wk"]
Region = Literal["europe", "usa", "asia", "crypto"]


@dataclass
class Instrument:
    """One stock of the scan universe."""
    ticker: str            # Yahoo ticker, e.g. "AIR.PA", "AAPL", "7203.T", "0700.HK"
    name: str              # Company name
    index: str             # Index key from config.yaml, e.g. "cac40"
    region: Region
    currency: str = ""     # e.g. "EUR", "USD", "JPY" (may be empty if unknown)


@dataclass
class Event:
    """Upcoming (or recent) corporate event, drawn on the chart timeline."""
    date: date
    kind: Literal["earnings", "dividend", "split", "other"]
    label: str             # Short human label, e.g. "Résultats T4", "Ex-dividende"


@dataclass
class Pattern:
    """A bullish reversal chart pattern (chartist figure or candlestick)."""
    name: str                                   # e.g. "double_bottom", "inverse_head_shoulders",
                                                # "falling_wedge", "triple_bottom", "rounding_bottom",
                                                # "hammer", "bullish_engulfing", "morning_star", "piercing"
    label: str                                  # French label for display, e.g. "Double creux"
    status: Literal["completed", "forming"]     # completed = breakout done; forming = near neckline
    confidence: float                           # 0..1
    neckline: Optional[float] = None            # breakout level (price) if relevant
    target: Optional[float] = None              # measured-move target if relevant
    points: list[tuple[pd.Timestamp, float]] = field(default_factory=list)  # key pivots to draw
    start: Optional[pd.Timestamp] = None
    end: Optional[pd.Timestamp] = None


@dataclass
class Level:
    """A key price level (support / resistance)."""
    price: float
    kind: Literal["support", "resistance", "high_52w", "low_52w", "pivot"]
    strength: int = 1      # number of touches / importance (>=1)


@dataclass
class Divergence:
    bullish: bool = False
    bearish: bool = False
    details: list[str] = field(default_factory=list)   # French human-readable explanations


@dataclass
class Signal:
    """Result of evaluating one instrument on one timeframe. Produced by signals.evaluate()."""
    instrument: Instrument
    timeframe: Timeframe
    asof: pd.Timestamp                 # date of the last bar used
    close: float
    score: float                       # 0..100
    passed: bool                       # True if all REQUIRED criteria pass and score >= min_score
    criteria: dict[str, bool]          # criterion key -> pass/fail (keys listed in config.yaml `criteria`)
    values: dict[str, float]           # e.g. sma30, sma50, sma200, rsi, mom, vol_ratio, value_avg, atr
    patterns: list[Pattern] = field(default_factory=list)
    levels: list[Level] = field(default_factory=list)
    divergence: Divergence = field(default_factory=Divergence)
    events: list[Event] = field(default_factory=list)
    stop: Optional[float] = None       # suggested stop (ATR based / below pattern low)
    target: Optional[float] = None     # suggested target (pattern target or next resistance)
    risk_reward: Optional[float] = None
    warnings: list[str] = field(default_factory=list)  # French, e.g. "Résultats dans 3 jours"
    chart_path: Optional[str] = None   # filled by chart.render_chart()

    @property
    def key(self) -> str:
        """Dedup key used by state.py."""
        return f"{self.instrument.ticker}|{self.timeframe}"

    def to_dict(self) -> dict[str, Any]:
        """JSON-serialisable dict (Timestamps/dates -> ISO strings)."""
        def conv(o: Any) -> Any:
            if isinstance(o, (pd.Timestamp, date)):
                return o.isoformat()
            if isinstance(o, dict):
                return {k: conv(v) for k, v in o.items()}
            if isinstance(o, (list, tuple)):
                return [conv(v) for v in o]
            if isinstance(o, float) and o != o:  # NaN
                return None
            return o
        return conv(asdict(self))
