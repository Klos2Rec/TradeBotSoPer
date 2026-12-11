"""Tests for scanner.state (load/save, cooldown dedup, history pruning)."""
from __future__ import annotations

from datetime import date, timedelta

import pandas as pd

from scanner.models import Instrument, Signal
from scanner.state import (
    HISTORY_KEEP_DAYS,
    empty_state,
    history_since,
    load_state,
    record,
    save_state,
    should_notify,
)


def _sig(ticker: str = "AIR.PA", timeframe: str = "1d", score: float = 80.0) -> Signal:
    return Signal(
        instrument=Instrument(ticker=ticker, name="Airbus", index="cac40", region="europe", currency="EUR"),
        timeframe=timeframe,
        asof=pd.Timestamp("2026-01-20"),
        close=150.0,
        score=score,
        passed=True,
        criteria={"trend_ma_order": True},
        values={"rsi": 42.0},
    )


def test_load_missing_and_corrupt_returns_empty(tmp_path):
    missing = tmp_path / "nope.json"
    st = load_state(str(missing))
    assert st["last_notified"] == {}
    assert st["history"] == []

    bad = tmp_path / "bad.json"
    bad.write_text("{not valid json", encoding="utf-8")
    st2 = load_state(str(bad))
    assert st2["last_notified"] == {}
    assert st2["history"] == []


def test_save_and_load_roundtrip(tmp_path):
    path = tmp_path / "sub" / "signals.json"
    st = empty_state()
    record(st, _sig("AIR.PA", "1d", 82.0), today=date(2026, 1, 20))
    save_state(st, str(path))

    loaded = load_state(str(path))
    assert loaded["last_notified"]["AIR.PA|1d"] == "2026-01-20"
    assert len(loaded["history"]) == 1
    assert loaded["history"][0]["instrument"]["ticker"] == "AIR.PA"
    assert loaded["history"][0]["score"] == 82.0


def test_cooldown_per_timeframe():
    cfg = {"dedup": {"cooldown_days": {"1d": 10, "1wk": 28}}}
    st = empty_state()
    s_d = _sig("AIR.PA", "1d")
    s_w = _sig("AIR.PA", "1wk")

    d0 = date(2026, 1, 1)
    assert should_notify(st, s_d, cfg, today=d0) is True
    assert should_notify(st, s_w, cfg, today=d0) is True

    record(st, s_d, today=d0)
    # Daily is in cooldown for 9 days, weekly is independent
    assert should_notify(st, s_d, cfg, today=d0 + timedelta(days=9)) is False
    assert should_notify(st, s_d, cfg, today=d0 + timedelta(days=10)) is True
    assert should_notify(st, s_w, cfg, today=d0 + timedelta(days=1)) is True

    record(st, s_w, today=d0)
    assert should_notify(st, s_w, cfg, today=d0 + timedelta(days=27)) is False
    assert should_notify(st, s_w, cfg, today=d0 + timedelta(days=28)) is True


def test_record_dedupes_same_day_and_prunes_old_history():
    st = empty_state()
    d_old = date(2025, 9, 1)
    d_recent = date(2026, 1, 10)
    d_today = date(2026, 1, 20)

    record(st, _sig("OLD.PA", "1d", 70.0), today=d_old)
    record(st, _sig("REC.PA", "1d", 75.0), today=d_recent)
    record(st, _sig("AIR.PA", "1d", 80.0), today=d_today)
    # Re-recording same key on same day updates instead of duplicating
    record(st, _sig("AIR.PA", "1d", 88.0), today=d_today)

    keys = [(h["key"], h["date"]) for h in st["history"]]
    assert ("OLD.PA|1d", d_old.isoformat()) not in keys  # > 90 days old
    assert ("REC.PA|1d", d_recent.isoformat()) in keys
    assert keys.count(("AIR.PA|1d", d_today.isoformat())) == 1
    air = [h for h in st["history"] if h["key"] == "AIR.PA|1d"][0]
    assert air["score"] == 88.0

    # history_since filters by requested window and sorts newest first
    last_5 = history_since(st, days=5, today=d_today)
    assert [h["key"] for h in last_5] == ["AIR.PA|1d"]
    last_30 = history_since(st, days=30, today=d_today)
    assert [h["key"] for h in last_30] == ["AIR.PA|1d", "REC.PA|1d"]
    assert HISTORY_KEEP_DAYS == 90
