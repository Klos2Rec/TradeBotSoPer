"""OHLCV download: Yahoo Finance (yfinance) in batches, Stooq CSV as fallback.

Public API
----------
* ``fetch_ohlcv(tickers, timeframe, cfg) -> dict[str, pd.DataFrame]``
* ``fetch_index(ticker, timeframe, cfg) -> pd.DataFrame | None``

Every returned DataFrame follows the contract of ``scanner/models.py``:
tz-naive ``DatetimeIndex`` ascending, columns ``Open, High, Low, Close, Volume`` (float).

Pure helpers (unit tested without network): ``normalize_ohlcv``, ``split_download``,
``stooq_candidates``, ``stooq_symbol``, ``parse_stooq_csv``, ``trim_period``.
"""
from __future__ import annotations

import io
import logging
import re
import time
from typing import Any, Optional

import pandas as pd
import requests

try:  # imported lazily-safe so pure helpers stay testable even without yfinance
    import yfinance as yf
except Exception:  # pragma: no cover
    yf = None  # type: ignore[assignment]

log = logging.getLogger(__name__)

OHLCV_COLS = ["Open", "High", "Low", "Close", "Volume"]
_FIELDS = {"Open", "High", "Low", "Close", "Adj Close", "Volume"}
_COL_ALIASES = {
    "open": "Open", "high": "High", "low": "Low", "close": "Close",
    "adjclose": "Adj Close", "volume": "Volume", "date": "Date", "datetime": "Date",
}

STOOQ_URL = "https://stooq.com/q/d/l/"
STOOQ_SUFFIX = {"": ".us", ".DE": ".de", ".L": ".uk", ".T": ".jp", ".HK": ".hk"}
STOOQ_INDEX = {
    "^GSPC": "^spx", "^NDX": "^ndx", "^DJI": "^dji", "^N225": "^nkx",
    "^HSI": "^hsi", "^GDAXI": "^dax", "^FCHI": "^cac", "^FTSE": "^ukx",
}
HTTP_HEADERS = {"User-Agent": "Mozilla/5.0 (compatible; StockScanner/1.0)"}

DEFAULT_PERIOD = {"1d": "2y", "1wk": "10y"}


# --------------------------------------------------------- normalisation ----
def normalize_ohlcv(df: Optional[pd.DataFrame]) -> Optional[pd.DataFrame]:
    """Coerce any OHLCV-like frame to the contract; None if unusable/empty."""
    if df is None or len(df) == 0:
        return None
    df = df.copy()
    if isinstance(df.columns, pd.MultiIndex):  # unexpected: keep last level (field names)
        df.columns = [str(c[-1]) for c in df.columns]
    rename = {}
    for c in df.columns:
        key = str(c).strip().lower().replace(" ", "").replace("_", "")
        if key in _COL_ALIASES:
            rename[c] = _COL_ALIASES[key]
    df = df.rename(columns=rename)
    df = df.loc[:, ~pd.Index(df.columns).duplicated()]
    if "Close" not in df.columns and "Adj Close" in df.columns:
        df["Close"] = df["Adj Close"]
    if "Date" in df.columns:
        df = df.set_index("Date")
    if "Close" not in df.columns:
        return None

    idx = pd.to_datetime(df.index, errors="coerce")
    if getattr(idx, "tz", None) is not None:
        idx = idx.tz_localize(None)
    df.index = idx
    df = df.loc[~df.index.isna()].copy()

    df["Close"] = pd.to_numeric(df["Close"], errors="coerce")
    for c in ("Open", "High", "Low"):
        if c not in df.columns:
            df[c] = df["Close"]
    if "Volume" not in df.columns:
        df["Volume"] = 0.0
    df = df[OHLCV_COLS].apply(pd.to_numeric, errors="coerce").astype(float)
    df = df.dropna(subset=["Close"])
    for c in ("Open", "High", "Low"):
        df[c] = df[c].fillna(df["Close"])
    df["Volume"] = df["Volume"].fillna(0.0)
    df = df.sort_index()
    df = df[~df.index.duplicated(keep="last")]
    df.index.name = "Date"
    return df if len(df) else None


def split_download(raw: Optional[pd.DataFrame], tickers: list[str]) -> dict[str, pd.DataFrame]:
    """Split a ``yf.download`` result into one normalised frame per ticker.

    Handles MultiIndex columns in either order ((ticker, field) with group_by='ticker'
    or (field, ticker)) and the flat columns returned for a single ticker by
    older yfinance versions.
    """
    out: dict[str, pd.DataFrame] = {}
    if raw is None or len(raw) == 0:
        return out
    cols = raw.columns
    if isinstance(cols, pd.MultiIndex):
        lvl0 = {str(v) for v in cols.get_level_values(0)}
        lvl1 = {str(v) for v in cols.get_level_values(1)}
        tlevel = 1 if (lvl0 & _FIELDS and not lvl1 & _FIELDS) else 0
        available = {str(v) for v in cols.get_level_values(tlevel)}
        for t in tickers:
            if t not in available:
                continue
            try:
                sub = raw.xs(t, axis=1, level=tlevel)
            except KeyError:
                continue
            if isinstance(sub, pd.Series):
                continue
            sub = sub.dropna(how="all")
            norm = normalize_ohlcv(sub)
            if norm is not None:
                out[t] = norm
    elif len(tickers) == 1:
        norm = normalize_ohlcv(raw.dropna(how="all"))
        if norm is not None:
            out[tickers[0]] = norm
    return out


def trim_period(df: Optional[pd.DataFrame], period: Optional[str]) -> Optional[pd.DataFrame]:
    """Keep only the last ``period`` ('2y', '10y', '6mo', '30d', '52wk'; 'max' keeps all)."""
    if df is None or len(df) == 0 or not period:
        return df
    m = re.fullmatch(r"(\d+)\s*(d|wk|mo|y)", str(period).strip().lower())
    if not m:
        return df
    n, unit = int(m.group(1)), m.group(2)
    offset = {
        "d": pd.DateOffset(days=n), "wk": pd.DateOffset(weeks=n),
        "mo": pd.DateOffset(months=n), "y": pd.DateOffset(years=n),
    }[unit]
    start = df.index.max() - offset
    return df[df.index >= start]


# ---------------------------------------------------------------- Stooq ----
def stooq_candidates(ticker: str) -> list[str]:
    """Yahoo ticker -> candidate Stooq symbols ([] if unmappable).

    AAPL -> aapl.us, SAP.DE -> sap.de, BT-A.L -> bt-a.uk, 7203.T -> 7203.jp,
    0700.HK -> [700.hk, 0700.hk], ^GSPC -> ^spx.
    """
    t = (ticker or "").strip().upper()
    if not t:
        return []
    if t.startswith("^"):
        s = STOOQ_INDEX.get(t)
        return [s] if s else []
    if "." in t:
        base, suf = t.rsplit(".", 1)
        suf = "." + suf
    else:
        base, suf = t, ""
    if not base or suf not in STOOQ_SUFFIX:
        return []
    stooq_suf = STOOQ_SUFFIX[suf]
    cands: list[str] = []
    if suf == ".HK" and base.isdigit():
        cands.append(f"{int(base)}{stooq_suf}")
    cands.append(f"{base.lower()}{stooq_suf}")
    return list(dict.fromkeys(cands))


def stooq_symbol(ticker: str) -> Optional[str]:
    c = stooq_candidates(ticker)
    return c[0] if c else None


def parse_stooq_csv(text: Optional[str]) -> Optional[pd.DataFrame]:
    """Stooq CSV (Date,Open,High,Low,Close,Volume) -> contract frame; None on 'No data'."""
    if not text or not text.strip():
        return None
    first = text.strip().splitlines()[0]
    if "date" not in first.lower() or "close" not in first.lower():
        return None
    try:
        df = pd.read_csv(io.StringIO(text))
    except Exception:
        return None
    return normalize_ohlcv(df)


def _stooq_get(symbol: str, interval: str, timeout: int = 30) -> Optional[str]:
    """Raw CSV text from Stooq, None on HTTP error. interval: 'd' or 'w'."""
    resp = requests.get(STOOQ_URL, params={"s": symbol, "i": interval},
                        headers=HTTP_HEADERS, timeout=timeout)
    if resp.status_code != 200:
        return None
    return resp.text


def fetch_stooq(ticker: str, timeframe: str, period: Optional[str] = None) -> Optional[pd.DataFrame]:
    """Download one ticker from Stooq; None if unmappable or unavailable. Never raises."""
    interval = "w" if timeframe == "1wk" else "d"
    for sym in stooq_candidates(ticker):
        try:
            df = parse_stooq_csv(_stooq_get(sym, interval))
        except Exception as exc:
            log.debug("stooq %s (%s): %s", ticker, sym, exc)
            continue
        if df is not None and len(df):
            return trim_period(df, period)
    return None


# ---------------------------------------------------------------- Yahoo ----
def _yf_download(tickers: list[str], period: str, interval: str) -> Optional[pd.DataFrame]:
    if yf is None:
        raise RuntimeError("yfinance n'est pas installé")
    return yf.download(
        tickers=list(tickers), period=period, interval=interval,
        group_by="ticker", auto_adjust=True, threads=True, progress=False,
    )


def _download_batch(batch: list[str], period: str, interval: str, retries: int,
                    pause: float) -> dict[str, pd.DataFrame]:
    """Download one batch with retries + exponential backoff.

    Missing tickers are retried only when a large part of the batch failed
    (a few missing usually means delisted/invalid tickers -> Stooq fallback).
    """
    result: dict[str, pd.DataFrame] = {}
    todo = list(batch)
    retries = max(1, int(retries))
    for attempt in range(retries):
        try:
            raw = _yf_download(todo, period, interval)
            result.update(split_download(raw, todo))
        except Exception as exc:
            log.warning("yfinance: échec du lot (%d titres, essai %d/%d): %s",
                        len(todo), attempt + 1, retries, exc)
        todo = [t for t in todo if t not in result]
        if not todo:
            break
        if result and len(todo) <= max(1, int(0.2 * len(batch))):
            break
        if attempt < retries - 1:
            time.sleep(pause * (2 ** attempt))
    return result


def _data_cfg(cfg: dict, timeframe: str) -> dict[str, Any]:
    d = (cfg or {}).get("data") or {}
    hist = d.get("history") or {}
    return {
        "interval": "1wk" if timeframe == "1wk" else "1d",
        "period": str(hist.get(timeframe) or DEFAULT_PERIOD.get(timeframe, "2y")),
        "batch_size": max(1, int(d.get("batch_size", 50))),
        "retries": int(d.get("retries", 3)),
        "pause": float(d.get("pause_seconds", 2)),
        "min_bars": int(d.get("min_bars", 220)),
        "fallback": bool(d.get("fallback_stooq", True)),
    }


def fetch_ohlcv(tickers: list[str], timeframe: str, cfg: dict) -> dict[str, pd.DataFrame]:
    """OHLCV per ticker for ``timeframe`` ('1d' or '1wk').

    Tickers with fewer than ``data.min_bars`` bars (or no data at all) are left out.
    Never raises for individual tickers; the result keeps the input order.
    """
    p = _data_cfg(cfg, timeframe)
    uniq = list(dict.fromkeys(t.strip() for t in tickers if t and str(t).strip()))
    got: dict[str, pd.DataFrame] = {}

    for i in range(0, len(uniq), p["batch_size"]):
        batch = uniq[i:i + p["batch_size"]]
        for t, df in _download_batch(batch, p["period"], p["interval"], p["retries"], p["pause"]).items():
            if len(df) >= p["min_bars"]:
                got[t] = df
        if i + p["batch_size"] < len(uniq):
            time.sleep(p["pause"])

    missing = [t for t in uniq if t not in got]
    if missing and p["fallback"]:
        n_ok = 0
        for t in missing:
            if not stooq_candidates(t):
                continue
            df = fetch_stooq(t, timeframe, p["period"])
            if df is not None and len(df) >= p["min_bars"]:
                got[t] = df
                n_ok += 1
            time.sleep(min(p["pause"], 1.0) * 0.5)
        log.info("stooq: %d/%d titres récupérés en secours", n_ok, len(missing))

    still = [t for t in uniq if t not in got]
    if still:
        log.info("données indisponibles ou insuffisantes pour %d titres: %s%s",
                 len(still), ", ".join(still[:20]), " ..." if len(still) > 20 else "")
    return {t: got[t] for t in uniq if t in got}


def fetch_index(ticker: str, timeframe: str, cfg: dict) -> Optional[pd.DataFrame]:
    """Market index OHLCV (e.g. '^GSPC'); None if unavailable. Never raises."""
    if not ticker:
        return None
    try:
        return fetch_ohlcv([ticker], timeframe, cfg).get(ticker)
    except Exception as exc:
        log.warning("indice %s indisponible: %s", ticker, exc)
        return None
