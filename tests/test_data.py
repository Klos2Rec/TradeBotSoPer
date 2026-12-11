"""Tests for scanner.data and scanner.events (synthetic fixtures, no network)."""
from __future__ import annotations

from datetime import date, datetime, timezone

import numpy as np
import pandas as pd
import pytest

from scanner import data as D
from scanner import events as E
from scanner.models import Event


def _make_ohlcv(n: int = 30, start: str = "2024-01-02", freq: str = "B",
                tz: str | None = None, base: float = 100.0) -> pd.DataFrame:
    idx = pd.date_range(start, periods=n, freq=freq, tz=tz)
    close = np.linspace(base, base + n - 1, n)
    return pd.DataFrame(
        {
            "Open": close - 0.5,
            "High": close + 1.0,
            "Low": close - 1.0,
            "Close": close,
            "Volume": np.full(n, 1000.0),
        },
        index=idx,
    )


def _to_stooq_csv(df: pd.DataFrame) -> str:
    lines = ["Date,Open,High,Low,Close,Volume"]
    for ts, row in df.iterrows():
        lines.append(
            f"{ts.strftime('%Y-%m-%d')},{row['Open']},{row['High']},"
            f"{row['Low']},{row['Close']},{int(row['Volume'])}"
        )
    return "\n".join(lines) + "\n"


# ------------------------------------------------------------ normalize_ohlcv
def test_normalize_ohlcv_contract():
    df = _make_ohlcv(10, tz="Europe/Paris").iloc[::-1].copy()
    # Add duplicate date, NaN Close, NaN Open/Volume
    dup = df.iloc[[0]].copy()
    dup["Close"] = 999.0
    df = pd.concat([df, dup])
    df.iloc[2, df.columns.get_loc("Close")] = np.nan
    df.iloc[3, df.columns.get_loc("Open")] = np.nan
    df.iloc[3, df.columns.get_loc("Volume")] = np.nan

    out = D.normalize_ohlcv(df)
    assert out is not None
    assert list(out.columns) == D.OHLCV_COLS
    assert out.index.tz is None
    assert out.index.is_monotonic_increasing
    assert not out.index.has_duplicates
    assert len(out) == 9  # 10 - 1 NaN Close (duplicate collapsed)
    for c in D.OHLCV_COLS:
        assert np.issubdtype(out[c].dtype, np.floating)
    assert not out["Close"].isna().any()
    assert not out["Open"].isna().any()
    assert not out["Volume"].isna().any()


def test_normalize_ohlcv_lowercase_and_date_col():
    raw = pd.DataFrame({
        "date": ["2024-01-03", "2024-01-02"],
        "open": [10, 9],
        "high": [11, 10],
        "low": [9, 8],
        "close": [10.5, 9.5],
        "volume": [100, 200],
    })
    out = D.normalize_ohlcv(raw)
    assert out is not None
    assert list(out.columns) == D.OHLCV_COLS
    assert list(out["Close"]) == [9.5, 10.5]
    assert out.index[0] == pd.Timestamp("2024-01-02")


def test_normalize_ohlcv_empty_or_invalid():
    assert D.normalize_ohlcv(None) is None
    assert D.normalize_ohlcv(pd.DataFrame()) is None
    assert D.normalize_ohlcv(pd.DataFrame({"Foo": [1, 2]})) is None


# ------------------------------------------------------------ split_download
def test_split_download_multiindex_ticker_first():
    a = _make_ohlcv(5, base=10.0)
    b = _make_ohlcv(5, base=50.0)
    empty = pd.DataFrame(np.nan, index=a.index, columns=D.OHLCV_COLS)
    raw = pd.concat({"AAPL": a, "MSFT": b, "BAD": empty}, axis=1)

    res = D.split_download(raw, ["AAPL", "MSFT", "BAD", "MISSING"])
    assert set(res.keys()) == {"AAPL", "MSFT"}
    assert res["AAPL"]["Close"].iloc[0] == 10.0
    assert res["MSFT"]["Close"].iloc[0] == 50.0


def test_split_download_multiindex_field_first():
    a = _make_ohlcv(5, base=20.0)
    b = _make_ohlcv(5, base=40.0)
    raw = pd.concat({"AAPL": a, "MSFT": b}, axis=1).swaplevel(axis=1).sort_index(axis=1)

    res = D.split_download(raw, ["AAPL", "MSFT"])
    assert set(res.keys()) == {"AAPL", "MSFT"}
    assert res["AAPL"]["Close"].iloc[-1] == 24.0
    assert res["MSFT"]["Close"].iloc[-1] == 44.0


def test_split_download_single_flat():
    a = _make_ohlcv(6, base=15.0)
    res = D.split_download(a, ["AAPL"])
    assert list(res.keys()) == ["AAPL"]
    assert len(res["AAPL"]) == 6
    assert D.split_download(None, ["AAPL"]) == {}


# ------------------------------------------------------------ Stooq helpers
@pytest.mark.parametrize(
    "ticker, expected",
    [
        ("AAPL", ["aapl.us"]),
        ("BRK-B", ["brk-b.us"]),
        ("SAP.DE", ["sap.de"]),
        ("BT-A.L", ["bt-a.uk"]),
        ("7203.T", ["7203.jp"]),
        ("0700.HK", ["700.hk", "0700.hk"]),
        ("AIR.PA", []),
        ("ASML.AS", []),
        ("^GSPC", ["^spx"]),
        ("^N225", ["^nkx"]),
        ("^UNKNOWN", []),
        ("", []),
    ],
)
def test_stooq_candidates(ticker, expected):
    assert D.stooq_candidates(ticker) == expected


def test_parse_stooq_csv():
    df = _make_ohlcv(5, base=120.0)
    parsed = D.parse_stooq_csv(_to_stooq_csv(df))
    assert parsed is not None
    assert len(parsed) == 5
    assert list(parsed.columns) == D.OHLCV_COLS
    assert parsed["Close"].iloc[0] == 120.0

    assert D.parse_stooq_csv("No data") is None
    assert D.parse_stooq_csv("") is None
    assert D.parse_stooq_csv("<html>error</html>") is None


def test_trim_period():
    df = _make_ohlcv(400, start="2022-01-03", freq="B")
    trimmed = D.trim_period(df, "6mo")
    assert trimmed is not None
    assert len(trimmed) < len(df)
    assert trimmed.index.min() >= df.index.max() - pd.DateOffset(months=6)
    assert len(D.trim_period(df, "max")) == len(df)


# ------------------------------------------------------------ fetch_ohlcv
def _data_cfg(**over):
    d = {
        "history": {"1d": "2y", "1wk": "10y"},
        "batch_size": 2,
        "retries": 2,
        "pause_seconds": 0,
        "fallback_stooq": True,
        "min_bars": 20,
    }
    d.update(over)
    return {"data": d}


def test_fetch_ohlcv_batches_min_bars_and_stooq_fallback(monkeypatch):
    monkeypatch.setattr(D.time, "sleep", lambda *_: None)
    calls = []

    long_a = _make_ohlcv(25, base=100.0)
    short_b = _make_ohlcv(10, base=50.0)  # below min_bars=20
    stooq_c = _make_ohlcv(25, base=200.0)

    def fake_yf(tickers, period, interval):
        calls.append((list(tickers), period, interval))
        frames = {}
        if "MSFT" in tickers:
            frames["MSFT"] = long_a
        if "SHORT.DE" in tickers:
            frames["SHORT.DE"] = short_b
        return pd.concat(frames, axis=1) if frames else pd.DataFrame()

    stooq_calls = []

    def fake_stooq(sym, interval, timeout=30):
        stooq_calls.append((sym, interval))
        if sym == "aapl.us":
            return _to_stooq_csv(stooq_c)
        return "No data"

    monkeypatch.setattr(D, "_yf_download", fake_yf)
    monkeypatch.setattr(D, "_stooq_get", fake_stooq)

    res = D.fetch_ohlcv(["MSFT", "SHORT.DE", "AAPL", "AIR.PA", "MSFT"], "1d", _data_cfg())
    assert list(res.keys()) == ["MSFT", "AAPL"]
    assert len(res["MSFT"]) == 25
    assert len(res["AAPL"]) == 25
    # Batch size 2 -> first batch ["MSFT", "SHORT.DE"], second ["AAPL", "AIR.PA"]
    assert calls[0][0] == ["MSFT", "SHORT.DE"]
    assert all(period == "2y" and interval == "1d" for _, period, interval in calls)
    # AIR.PA is unmappable so never requested on Stooq
    assert all(sym != "air.pa" for sym, _ in stooq_calls)
    assert ("aapl.us", "d") in stooq_calls


def test_fetch_ohlcv_retries_and_weekly(monkeypatch):
    monkeypatch.setattr(D.time, "sleep", lambda *_: None)
    attempts = {"n": 0}
    seen_args = []
    weekly = _make_ohlcv(30, start="2020-01-03", freq="W-FRI", base=80.0)

    def fake_yf(tickers, period, interval):
        attempts["n"] += 1
        seen_args.append((period, interval))
        if attempts["n"] == 1:
            raise RuntimeError("temporary yahoo error")
        return weekly

    monkeypatch.setattr(D, "_yf_download", fake_yf)
    res = D.fetch_ohlcv(["AAPL"], "1wk", _data_cfg(retries=3, fallback_stooq=False))
    assert attempts["n"] == 2
    assert seen_args == [("10y", "1wk"), ("10y", "1wk")]
    assert "AAPL" in res and len(res["AAPL"]) == 30


def test_fetch_index(monkeypatch):
    monkeypatch.setattr(D.time, "sleep", lambda *_: None)
    idx_df = _make_ohlcv(25, base=5000.0)
    monkeypatch.setattr(D, "_yf_download", lambda tickers, period, interval: idx_df)
    got = D.fetch_index("^GSPC", "1d", _data_cfg(fallback_stooq=False))
    assert got is not None and len(got) == 25
    assert D.fetch_index("", "1d", _data_cfg()) is None


# ------------------------------------------------------------ events
def test_to_date_variants():
    assert E.to_date(date(2025, 5, 10)) == date(2025, 5, 10)
    assert E.to_date(datetime(2025, 5, 10, 14, 30, tzinfo=timezone.utc)) == date(2025, 5, 10)
    assert E.to_date(pd.Timestamp("2025-05-10 09:00", tz="America/New_York")) == date(2025, 5, 10)
    assert E.to_date("2025-05-10") == date(2025, 5, 10)
    assert E.to_date(1746835200) == date(2025, 5, 10)
    assert E.to_date(None) is None
    assert E.to_date(float("nan")) is None
    assert E.to_date("not-a-date") is None


def test_calendar_to_dict_formats():
    d = E.calendar_to_dict({"Earnings Date": [date(2025, 5, 1)], "Ex-Dividend Date": date(2025, 5, 15)})
    assert d["Earnings Date"] == [date(2025, 5, 1)]
    assert d["Ex-Dividend Date"] == [date(2025, 5, 15)]

    df_rows = pd.DataFrame({0: [pd.Timestamp("2025-05-01"), pd.Timestamp("2025-05-15")]},
                           index=["Earnings Date", "Ex-Dividend Date"])
    d2 = E.calendar_to_dict(df_rows)
    assert len(d2["Earnings Date"]) == 1 and len(d2["Ex-Dividend Date"]) == 1

    df_cols = pd.DataFrame({"Earnings Date": [pd.Timestamp("2025-05-01")]})
    d3 = E.calendar_to_dict(df_cols)
    assert len(d3["Earnings Date"]) == 1

    assert E.calendar_to_dict(None) == {}
    assert E.calendar_to_dict(pd.DataFrame()) == {}


class _FakeTicker:
    def __init__(self, calendar=None, earnings_dates=None, cal_err=False, ed_err=False):
        self._calendar = calendar
        self._ed = earnings_dates
        self._cal_err = cal_err
        self._ed_err = ed_err

    @property
    def calendar(self):
        if self._cal_err:
            raise RuntimeError("calendar error")
        return self._calendar

    def get_earnings_dates(self, limit=8):
        if self._ed_err:
            raise RuntimeError("earnings_dates error")
        return self._ed


def test_get_events_dict_calendar_and_dedup(monkeypatch):
    today = date(2025, 5, 1)
    # Calendar has an estimated earnings date 2 days away from get_earnings_dates -> deduped
    cal = {
        "Earnings Date": [date(2025, 5, 22), date(2025, 5, 26)],
        "Ex-Dividend Date": date(2025, 5, 10),
    }
    ed = pd.DataFrame(
        {"EPS Estimate": [1.5, 1.4, 1.3, 1.2]},
        index=pd.DatetimeIndex([
            pd.Timestamp("2025-04-20", tz="UTC"),  # too old (< today - 5d)
            pd.Timestamp("2025-05-20", tz="UTC"),  # in window
            pd.Timestamp("2025-08-15", tz="UTC"),  # in window
            pd.Timestamp("2025-11-01", tz="UTC"),  # beyond horizon=120
        ]),
    )
    monkeypatch.setattr(E, "_make_ticker", lambda t: _FakeTicker(calendar=cal, earnings_dates=ed))

    evts = E.get_events("AAPL", horizon_days=120, today=today)
    assert all(isinstance(e, Event) for e in evts)
    assert [(e.date, e.kind, e.label) for e in evts] == [
        (date(2025, 5, 10), "dividend", "Ex-dividende"),
        (date(2025, 5, 20), "earnings", "Résultats"),
        (date(2025, 8, 15), "earnings", "Résultats"),
    ]


def test_get_events_dataframe_calendar_only(monkeypatch):
    today = date(2025, 5, 1)
    cal = pd.DataFrame(
        {0: [pd.Timestamp("2025-04-28"), pd.Timestamp("2025-06-01")]},
        index=["Earnings Date", "Ex-Dividend Date"],
    )
    monkeypatch.setattr(E, "_make_ticker", lambda t: _FakeTicker(calendar=cal, ed_err=True))

    evts = E.get_events("AIR.PA", horizon_days=90, today=today)
    assert [(e.date, e.kind) for e in evts] == [
        (date(2025, 4, 28), "earnings"),  # within today - 5d
        (date(2025, 6, 1), "dividend"),
    ]


def test_get_events_never_raises(monkeypatch):
    def boom(t):
        raise RuntimeError("network down")

    monkeypatch.setattr(E, "_make_ticker", boom)
    assert E.get_events("AAPL") == []

    monkeypatch.setattr(E, "_make_ticker", lambda t: _FakeTicker(cal_err=True, ed_err=True))
    assert E.get_events("AAPL") == []
