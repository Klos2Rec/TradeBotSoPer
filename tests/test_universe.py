"""Tests for scanner.universe (synthetic HTML / CSV fixtures, no network)."""
from __future__ import annotations

import os
import time

import pandas as pd
import pytest

from scanner import universe as U
from scanner.models import Instrument


# ------------------------------------------------------------ ticker mapping
@pytest.mark.parametrize(
    "raw, index_key, suffix, region, exchange, country, expected",
    [
        ("BRK.B", "sp500", "", "usa", None, None, "BRK-B"),
        ("AAPL", "nasdaq100", "", "usa", None, None, "AAPL"),
        ("NYSE: BF.B[3]", "sp500", "", "usa", None, None, "BF-B"),
        ("BT.A", "ftse100", ".L", "europe", None, None, "BT-A.L"),
        ("BP.", "ftse100", ".L", "europe", None, None, "BP.L"),
        ("AIR", "cac40", ".PA", "europe", None, None, "AIR.PA"),
        ("AI.PA", "cac40", ".PA", "europe", None, None, "AI.PA"),
        ("Euronext: MC", "sbf120", ".PA", "europe", None, None, "MC.PA"),
        ("ADS", "dax40", ".DE", "europe", None, None, "ADS.DE"),
        ("ADYEN", "aex", ".AS", "europe", None, None, "ADYEN.AS"),
        ("5", "hangseng", ".HK", "asia", None, None, "0005.HK"),
        (5, "hangseng", ".HK", "asia", None, None, "0005.HK"),
        (700.0, "hangseng", ".HK", "asia", None, None, "0700.HK"),
        ("SEHK: 9988", "hangseng", ".HK", "asia", None, None, "9988.HK"),
        ("0005.HK", "hangseng", ".HK", "asia", None, None, "0005.HK"),
        (7203, "nikkei225", ".T", "asia", None, None, "7203.T"),
        ("TYO: 6758", "nikkei225", ".T", "asia", None, None, "6758.T"),
        ("ADS", "eurostoxx50", "", "europe", "Xetra", "Germany", "ADS.DE"),
        ("ASML", "eurostoxx50", "", "europe", "Euronext Amsterdam", None, "ASML.AS"),
        ("ISP", "eurostoxx50", "", "europe", "Borsa Italiana", "Italy", "ISP.MI"),
        ("SAN", "eurostoxx50", "", "europe", None, "Spain", "SAN.MC"),
        ("NOKIA", "eurostoxx50", "", "europe", "Nasdaq Helsinki", None, "NOKIA.HE"),
        ("ENEL.MI", "eurostoxx50", "", "europe", None, None, "ENEL.MI"),
        ("XYZ", "eurostoxx50", "", "europe", None, None, None),
        ("", "sp500", "", "usa", None, None, None),
        (float("nan"), "sp500", "", "usa", None, None, None),
    ],
)
def test_to_yahoo_ticker(raw, index_key, suffix, region, exchange, country, expected):
    assert U.to_yahoo_ticker(raw, index_key, suffix, region, exchange, country) == expected


def test_find_columns():
    assert U.find_ticker_column(["Company", "Code ISIN", "Mnémonique"]) == "Mnémonique"
    assert U.find_ticker_column(["Symbol", "Security", "GICS Sector"]) == "Symbol"
    assert U.find_ticker_column(["Company", "Ticker symbol", "Index weighting"]) == "Ticker symbol"
    assert U.find_ticker_column(["Date", "Added Ticker", "Removed Ticker"]) is None
    assert U.find_ticker_column(["Company", "Sector"]) is None
    assert U.find_name_column(["Symbol", "Security", "GICS Sector"], skip=["Symbol"]) == "Security"
    assert U.find_name_column(["Société", "Mnémonique"], skip=["Mnémonique"]) == "Société"


def _sp500_like_html() -> str:
    rows = "".join(
        f"<tr><td>{s}</td><td>{n}</td><td>Tech</td></tr>"
        for s, n in [("AAPL", "Apple Inc."), ("MSFT", "Microsoft"), ("BRK.B", "Berkshire Hathaway"),
                     ("NVDA", "Nvidia"), ("GOOGL", "Alphabet"), ("BF.B", "Brown-Forman")]
    )
    changes = "".join(
        f"<tr><td>2024-0{i}-01</td><td>NEW{i}</td><td>New {i}</td><td>OLD{i}</td><td>Old {i}</td></tr>"
        for i in range(1, 9)
    )
    return f"""
    <html><body>
    <table class="wikitable" id="constituents">
      <thead><tr><th>Symbol</th><th>Security</th><th>GICS Sector</th></tr></thead>
      <tbody>{rows}</tbody>
    </table>
    <table class="wikitable" id="changes">
      <thead>
        <tr><th rowspan="2">Date</th><th colspan="2">Added</th><th colspan="2">Removed</th></tr>
        <tr><th>Ticker</th><th>Security</th><th>Ticker</th><th>Security</th></tr>
      </thead>
      <tbody>{changes}</tbody>
    </table>
    </body></html>"""


def test_parse_constituents_picks_constituent_table():
    icfg = {"region": "usa", "suffix": ""}
    df = U.parse_constituents(_sp500_like_html(), "sp500", icfg)
    assert list(df.columns) == U.CACHE_COLUMNS
    assert list(df["ticker"]) == ["AAPL", "MSFT", "BRK-B", "NVDA", "GOOGL", "BF-B"]
    assert df.loc[0, "name"] == "Apple Inc."
    assert set(df["index"]) == {"sp500"}
    assert set(df["region"]) == {"usa"}
    assert set(df["currency"]) == {"USD"}


def test_parse_eurostoxx_exchange_mapping():
    data = [("ADS", "Xetra", "Adidas", "Germany"), ("AIR", "Euronext Paris", "Airbus", "Netherlands"),
            ("ASML", "Euronext Amsterdam", "ASML Holding", "Netherlands"),
            ("ITX", "Bolsa de Madrid", "Inditex", "Spain"), ("ENEL", "Borsa Italiana", "Enel", "Italy"),
            ("ABI", "Euronext Brussels", "AB InBev", "Belgium")]
    rows = "".join(f"<tr><td>{a}</td><td>{b}</td><td>{c}</td><td>{d}</td></tr>" for a, b, c, d in data)
    html = ("<table><tr><th>Ticker</th><th>Main listing</th><th>Name</th>"
            f"<th>Registered office</th></tr>{rows}</table>")
    df = U.parse_constituents(html, "eurostoxx50", {"region": "europe", "suffix": ""})
    assert list(df["ticker"]) == ["ADS.DE", "AIR.PA", "ASML.AS", "ITX.MC", "ENEL.MI", "ABI.BR"]
    assert set(df["currency"]) == {"EUR"}


def test_parse_ftse_and_hangseng_tables():
    ftse = [("BP.", "BP"), ("BT.A", "BT Group"), ("HSBA", "HSBC"), ("RR.", "Rolls-Royce"),
            ("SHEL", "Shell"), ("AZN", "AstraZeneca")]
    rows = "".join(f"<tr><td>{n}</td><td>{t}</td><td>X</td></tr>" for t, n in ftse)
    html = f"<table><tr><th>Company</th><th>Ticker</th><th>FTSE industry classification</th></tr>{rows}</table>"
    df = U.parse_constituents(html, "ftse100", {"region": "europe", "suffix": ".L"})
    assert list(df["ticker"]) == ["BP.L", "BT-A.L", "HSBA.L", "RR.L", "SHEL.L", "AZN.L"]
    assert set(df["currency"]) == {"GBp"}

    hk = [("SEHK: 5", "HSBC"), ("SEHK: 700", "Tencent"), ("SEHK: 1", "CK Hutchison"),
          ("SEHK: 9988", "Alibaba"), ("SEHK: 2318", "Ping An"), ("SEHK: 388", "HKEX")]
    rows = "".join(f"<tr><td>{t}</td><td>{n}</td></tr>" for t, n in hk)
    html = f"<table><tr><th>Ticker</th><th>Name</th></tr>{rows}</table>"
    df = U.parse_constituents(html, "hangseng", {"region": "asia", "suffix": ".HK"})
    assert list(df["ticker"]) == ["0005.HK", "0700.HK", "0001.HK", "9988.HK", "2318.HK", "0388.HK"]
    assert set(df["currency"]) == {"HKD"}


def test_text_fallback_nikkei():
    items = "".join(
        f'<li><a href="#">{n}</a> (<a href="#">TYO</a>: <a href="#">{c}</a>)</li>'
        for n, c in [("Toyota Motor", "7203"), ("Sony Group", "6758"), ("SoftBank Group", "9984")]
    )
    html = f"<html><body><h2>Components</h2><ul>{items}<li>Unrelated</li></ul></body></html>"
    df = U.parse_constituents(html, "nikkei225", {"region": "asia", "suffix": ".T"})
    assert list(df["ticker"]) == ["7203.T", "6758.T", "9984.T"]
    assert df.loc[0, "name"] == "Toyota Motor"
    assert set(df["currency"]) == {"JPY"}


def test_constituents_from_tables_dataframe_fixture():
    t = pd.DataFrame({"Company": ["A", "B", "C", "D", "E"], "Ticker": ["AA", "BB", "CC", "DD", "EE"]})
    small = pd.DataFrame({"Company": ["Z"], "Ticker": ["ZZ"]})
    df = U.constituents_from_tables([small, t], "dax40", ".DE", "europe")
    assert list(df["ticker"]) == ["AA.DE", "BB.DE", "CC.DE", "DD.DE", "EE.DE"]
    assert U.constituents_from_tables([small], "dax40", ".DE", "europe").empty


# ---------------------------------------------------------- cache & loading
def _cfg(tmp_path, **over):
    cfg = {
        "indices": {
            "cac40": {"enabled": True, "region": "europe", "wiki": "http://x/cac", "suffix": ".PA"},
            "sbf120": {"enabled": True, "region": "europe", "wiki": "http://x/sbf", "suffix": ".PA"},
            "sp500": {"enabled": True, "region": "usa", "wiki": "http://x/sp", "suffix": ""},
            "dax40": {"enabled": False, "region": "europe", "wiki": "http://x/dax", "suffix": ".DE"},
        },
        "extra_tickers": {"europe": ["ASML.AS", "AIR.PA"], "usa": [{"ticker": "TSLA", "name": "Tesla"}], "asia": []},
        "universe_cache_days": 7,
        "paths": {"universe_dir": str(tmp_path)},
    }
    cfg.update(over)
    return cfg


def _write_csv(path, index_key, region, tickers):
    df = pd.DataFrame({
        "ticker": tickers, "name": [f"N {t}" for t in tickers],
        "index": index_key, "region": region, "currency": "EUR" if region == "europe" else "USD",
    })
    df.to_csv(path, index=False)


def _no_network(*a, **k):
    raise AssertionError("network must not be used")


def test_fresh_cache_used_and_dedup(tmp_path, monkeypatch):
    monkeypatch.setattr(U, "_fetch_html", _no_network)
    _write_csv(tmp_path / "cac40.csv", "cac40", "europe", ["AIR.PA", "MC.PA", "OR.PA"])
    _write_csv(tmp_path / "sbf120.csv", "sbf120", "europe", ["MC.PA", "UBI.PA"])
    _write_csv(tmp_path / "sp500.csv", "sp500", "usa", ["AAPL", "BRK-B"])
    cfg = _cfg(tmp_path)

    eu = U.load_universe(cfg, region="europe")
    assert [i.ticker for i in eu] == ["AIR.PA", "MC.PA", "OR.PA", "UBI.PA", "ASML.AS"]
    assert all(isinstance(i, Instrument) for i in eu)
    assert eu[0].index == "cac40" and eu[0].region == "europe" and eu[0].name == "N AIR.PA"
    assert eu[-1].index == "extra" and eu[-1].currency == "EUR"

    allr = U.load_universe(cfg)
    assert "TSLA" in [i.ticker for i in allr]
    assert [i.ticker for i in allr].count("MC.PA") == 1

    only = U.load_universe(cfg, indices=["sp500"])
    assert [i.ticker for i in only] == ["AAPL", "BRK-B"]


def test_stale_cache_refreshed_or_reused(tmp_path, monkeypatch):
    path = tmp_path / "sp500.csv"
    _write_csv(path, "sp500", "usa", ["AAPL", "MSFT", "NVDA", "GOOGL", "AMZN", "META"])
    old = time.time() - 30 * 86400
    os.utime(path, (old, old))
    cfg = _cfg(tmp_path)

    # scrape fails -> stale cache used
    def boom(*a, **k):
        raise RuntimeError("offline")
    monkeypatch.setattr(U, "_fetch_html", boom)
    res = U.get_index_constituents("sp500", cfg)
    assert [i.ticker for i in res][:2] == ["AAPL", "MSFT"]

    # scrape works -> cache rewritten
    monkeypatch.setattr(U, "_fetch_html", lambda url, session=None: _sp500_like_html())
    res = U.get_index_constituents("sp500", cfg)
    assert "BRK-B" in [i.ticker for i in res]
    assert U.cache_is_fresh(path, 7)
    cached = U.read_cache(path)
    assert cached is not None and "BRK-B" in list(cached["ticker"])


def test_no_cache_and_no_network_returns_empty(tmp_path, monkeypatch):
    def boom(*a, **k):
        raise RuntimeError("offline")
    monkeypatch.setattr(U, "_fetch_html", boom)
    assert U.get_index_constituents("cac40", _cfg(tmp_path)) == []


def test_cache_is_fresh(tmp_path):
    p = tmp_path / "x.csv"
    assert not U.cache_is_fresh(p, 7)
    p.write_text("ticker\nA\n")
    assert U.cache_is_fresh(p, 7)
    assert not U.cache_is_fresh(p, 7, now=time.time() + 8 * 86400)
