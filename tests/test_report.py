"""Tests for scanner.report (HTML generation, escaping, .nojekyll) and scanner.chart."""
from __future__ import annotations

import os
from datetime import date

import numpy as np
import pandas as pd

from scanner.chart import render_chart
from scanner.models import Event, Instrument, Level, Pattern, Signal
from scanner.report import write_report
from scanner.state import empty_state, record


def _ohlcv(n: int = 240, start: str = "2025-02-01") -> pd.DataFrame:
    idx = pd.bdate_range(start=start, periods=n)
    rng = np.random.default_rng(42)
    close = 100.0 + np.cumsum(rng.normal(0.08, 1.2, size=n))
    close = np.maximum(close, 5.0)
    open_ = np.concatenate([[close[0]], close[:-1]])
    high = np.maximum(open_, close) + rng.uniform(0.2, 1.5, size=n)
    low = np.minimum(open_, close) - rng.uniform(0.2, 1.5, size=n)
    vol = rng.integers(100_000, 2_000_000, size=n).astype(float)
    return pd.DataFrame(
        {"Open": open_, "High": high, "Low": low, "Close": close, "Volume": vol},
        index=idx,
    )


def _signal(ticker: str = "AIR.PA", name: str = "Airbus SE", chart_path: str | None = None,
            asof: pd.Timestamp | None = None) -> Signal:
    return Signal(
        instrument=Instrument(ticker=ticker, name=name, index="cac40", region="europe", currency="EUR"),
        timeframe="1d",
        asof=asof or pd.Timestamp("2026-01-20"),
        close=150.25,
        score=84.0,
        passed=True,
        criteria={"trend_ma_order": True, "rsi_range": True, "volume_confirmation": False},
        values={"rsi": 43.5, "mom": 1.2},
        patterns=[
            Pattern(
                name="double_bottom",
                label="Double creux",
                status="completed",
                confidence=0.8,
                neckline=148.0,
                target=162.0,
            )
        ],
        levels=[
            Level(price=142.0, kind="support", strength=3),
            Level(price=160.0, kind="resistance", strength=2),
        ],
        events=[Event(date=date(2026, 1, 28), kind="earnings", label="Résultats")],
        stop=141.0,
        target=162.0,
        risk_reward=2.2,
        warnings=["Résultats dans 8 jours"],
        chart_path=chart_path,
    )


def test_write_report_creates_html_nojekyll_and_relative_paths(tmp_path):
    docs = tmp_path / "docs"
    charts = docs / "charts"
    charts.mkdir(parents=True)
    chart_file = charts / "AIR.PA_1d.png"
    chart_file.write_bytes(b"\x89PNG\r\n\x1a\n")

    sig = _signal(chart_path=str(chart_file))
    st = empty_state()
    record(st, sig, today=date(2026, 1, 20))
    cfg = {"report": {"output_dir": str(docs), "history_days": 30}}
    run_info = {
        "date": date(2026, 1, 20),
        "region": "europe",
        "timeframe": "1d",
        "n_scanned": 120,
        "n_errors": 1,
        "duration": 42.3,
    }

    out = write_report([sig], st, cfg, run_info)
    assert os.path.isfile(out)
    assert os.path.isfile(docs / ".nojekyll")

    content = (docs / "index.html").read_text(encoding="utf-8")
    assert "AIR.PA" in content
    assert "Airbus SE" in content
    assert "Double creux (terminée)" in content
    assert 'src="charts/AIR.PA_1d.png"' in content
    assert "Historique des 30 derniers jours" in content
    assert "120 actions analysées" in content


def test_write_report_escapes_html_and_handles_empty(tmp_path):
    docs = tmp_path / "docs"
    cfg = {"report": {"output_dir": str(docs), "history_days": 30}}

    # Empty run
    write_report([], empty_state(), cfg, {"date": date(2026, 1, 20)})
    empty_html = (docs / "index.html").read_text(encoding="utf-8")
    assert "Aucun signal détecté" in empty_html
    assert "Aucun signal enregistré" in empty_html

    # XSS injection attempt in company name & warning
    evil = _signal(name='<img src=x onerror="alert(1)"> & Co')
    evil.warnings = ["<script>bad()</script>"]
    st = empty_state()
    record(st, evil, today=date(2026, 1, 20))
    write_report([evil], st, cfg, {"date": date(2026, 1, 20)})
    html_text = (docs / "index.html").read_text(encoding="utf-8")
    assert "<script>bad()</script>" not in html_text
    assert '<img src=x onerror="alert(1)">' not in html_text
    assert "&lt;script&gt;bad()&lt;/script&gt;" in html_text


def test_render_chart_with_events_and_empty_decorations(tmp_path):
    df = _ohlcv(240)
    last_date = df.index[-1]
    future_ev = Event(date=(last_date + pd.Timedelta(days=14)).date(), kind="earnings", label="Résultats")
    sig = _signal(asof=last_date)
    sig.close = float(df["Close"].iloc[-1])
    sig.stop = sig.close * 0.94
    sig.target = sig.close * 1.08
    sig.levels = [
        Level(price=sig.close * 0.95, kind="support", strength=2),
        Level(price=sig.close * 1.05, kind="resistance", strength=3),
    ]
    sig.patterns = [
        Pattern(
            name="double_bottom",
            label="Double creux",
            status="completed",
            confidence=0.8,
            neckline=sig.close * 0.99,
            points=[(df.index[-30], float(df["Low"].iloc[-30])), (df.index[-10], float(df["Low"].iloc[-10]))],
        )
    ]
    sig.events = [future_ev]

    out1 = tmp_path / "full.png"
    res1 = render_chart(sig, df, str(out1), bars=120)
    assert res1 == str(out1)
    assert sig.chart_path == str(out1)
    assert out1.is_file() and out1.stat().st_size > 1000

    # Empty levels/patterns/events and no precomputed indicators must not crash
    minimal = Signal(
        instrument=Instrument("AAPL", "Apple", "sp500", "usa", "USD"),
        timeframe="1d",
        asof=last_date,
        close=float(df["Close"].iloc[-1]),
        score=65.0,
        passed=True,
        criteria={},
        values={},
    )
    out2 = tmp_path / "minimal.png"
    render_chart(minimal, df, str(out2), bars=80)
    assert out2.is_file() and out2.stat().st_size > 1000
