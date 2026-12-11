"""Upcoming corporate events (earnings, ex-dividend) from Yahoo Finance.

Public API
----------
* ``get_events(ticker, horizon_days=120) -> list[Event]`` — never raises.

Only events dated in ``[today - 5 days, today + horizon_days]`` are returned,
sorted by date. Labels are French ("Résultats", "Ex-dividende").
"""
from __future__ import annotations

import logging
from datetime import date, datetime, timedelta
from typing import Any, Iterable, Optional

import numpy as np
import pandas as pd

try:
    import yfinance as yf
except Exception:  # pragma: no cover
    yf = None  # type: ignore[assignment]

from .models import Event

log = logging.getLogger(__name__)

PAST_DAYS = 5
EARNINGS_DEDUP_DAYS = 7
EARNINGS_KEYS = ("Earnings Date", "earningsDate", "Earnings Dates")
EXDIV_KEYS = ("Ex-Dividend Date", "exDividendDate", "Ex Dividend Date")


def _make_ticker(ticker: str) -> Any:
    if yf is None:
        raise RuntimeError("yfinance n'est pas installé")
    return yf.Ticker(ticker)


def to_date(x: Any) -> Optional[date]:
    """Any date-like (date, datetime, Timestamp, np.datetime64, str, epoch s) -> date or None."""
    if x is None:
        return None
    if type(x) is date:
        return x
    try:
        if isinstance(x, (int, float, np.integer, np.floating)) and not isinstance(x, bool):
            if x != x:
                return None
            if 1e9 <= float(x) < 1e11:  # epoch seconds
                ts = pd.Timestamp(int(x), unit="s")
            else:
                return None
        else:
            ts = pd.Timestamp(x)
    except Exception:
        return None
    if ts is pd.NaT or pd.isna(ts):
        return None
    if ts.tzinfo is not None:
        ts = ts.tz_localize(None)
    return ts.date()


def _as_list(v: Any) -> list[Any]:
    if v is None:
        return []
    if isinstance(v, (list, tuple, set)):
        return list(v)
    if isinstance(v, (pd.Index, pd.Series)):
        return v.tolist()
    if isinstance(v, np.ndarray):
        if np.issubdtype(v.dtype, np.datetime64):
            return pd.DatetimeIndex(v.ravel()).tolist()
        return list(np.ravel(v))
    return [v]


def calendar_to_dict(cal: Any) -> dict[str, list[Any]]:
    """Normalise ``Ticker.calendar`` (dict in recent yfinance, DataFrame in older) to key -> list."""
    if cal is None:
        return {}
    if isinstance(cal, dict):
        return {str(k): _as_list(v) for k, v in cal.items()}
    if isinstance(cal, pd.Series):
        return {str(k): _as_list(v) for k, v in cal.items()}
    if isinstance(cal, pd.DataFrame):
        if cal.empty:
            return {}
        keys = set(EARNINGS_KEYS) | set(EXDIV_KEYS)
        cols = {str(c) for c in cal.columns}
        if cols & keys:  # one column per field
            return {str(c): _as_list(cal[c].values) for c in cal.columns}
        out: dict[str, list[Any]] = {}
        for idx, row in cal.iterrows():  # one row per field
            out.setdefault(str(idx), []).extend(_as_list(row.values))
        return out
    return {}


def _dates_from(values: Iterable[Any]) -> list[date]:
    out = []
    for v in values:
        d = to_date(v)
        if d is not None:
            out.append(d)
    return out


def _first_key(d: dict[str, list[Any]], keys: Iterable[str]) -> list[Any]:
    for k in keys:
        if k in d:
            return d[k]
    return []


def get_events(ticker: str, horizon_days: int = 120, today: Optional[date] = None) -> list[Event]:
    """Earnings and ex-dividend dates for ``ticker`` within the horizon. [] on any error."""
    try:
        today = today or date.today()
        lo = today - timedelta(days=PAST_DAYS)
        hi = today + timedelta(days=int(horizon_days))
        tk = _make_ticker(ticker)

        cal: dict[str, list[Any]] = {}
        try:
            cal = calendar_to_dict(tk.calendar)
        except Exception as exc:
            log.debug("calendar %s: %s", ticker, exc)

        precise: list[date] = []
        try:
            ed = tk.get_earnings_dates(limit=8)
            if ed is not None and len(ed):
                precise = _dates_from(list(ed.index))
        except Exception as exc:
            log.debug("earnings_dates %s: %s", ticker, exc)

        # Calendar gives [start, end] of an estimated window: keep its first date only.
        cal_earn = _dates_from(_first_key(cal, EARNINGS_KEYS))[:1]

        earnings: list[date] = []
        for d in sorted(x for x in precise if lo <= x <= hi):
            if all(abs((d - e).days) > EARNINGS_DEDUP_DAYS for e in earnings):
                earnings.append(d)
        for d in cal_earn:
            if lo <= d <= hi and all(abs((d - e).days) > EARNINGS_DEDUP_DAYS for e in earnings):
                earnings.append(d)

        exdiv = sorted({d for d in _dates_from(_first_key(cal, EXDIV_KEYS)) if lo <= d <= hi})

        events = [Event(date=d, kind="earnings", label="Résultats") for d in earnings]
        events += [Event(date=d, kind="dividend", label="Ex-dividende") for d in exdiv]
        events.sort(key=lambda e: e.date)
        return events
    except Exception as exc:
        log.debug("événements indisponibles pour %s: %s", ticker, exc)
        return []
