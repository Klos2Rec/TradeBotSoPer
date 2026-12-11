"""Tests for scanner.notify (formatting, HTML escaping, Telegram API mocks)."""
from __future__ import annotations

from datetime import date
from unittest.mock import MagicMock, patch

import pandas as pd
import pytest

from scanner.models import Divergence, Event, Instrument, Level, Pattern, Signal
from scanner.notify import (
    CAPTION_LIMIT,
    format_message,
    format_summary,
    send_summary,
    send_telegram,
)


def _sample_signal(**overrides) -> Signal:
    inst = overrides.pop(
        "instrument",
        Instrument(ticker="AIR.PA", name="Airbus SE", index="cac40", region="europe", currency="EUR"),
    )
    defaults = dict(
        instrument=inst,
        timeframe="1d",
        asof=pd.Timestamp("2026-01-20"),
        close=152.4,
        score=85.0,
        passed=True,
        criteria={
            "trend_ma_order": True,
            "rsi_range": True,
            "momentum_cross": True,
            "liquidity": True,
            "volume_confirmation": False,
            "no_divergence": True,
            "reversal_pattern": True,
        },
        values={"rsi": 44.2, "mom": 1.35, "vol_ratio": 1.4, "bars_since_cross": 1},
        patterns=[
            Pattern(
                name="double_bottom",
                label="Double creux",
                status="completed",
                confidence=0.82,
                neckline=150.0,
                target=165.0,
            ),
            Pattern(
                name="falling_wedge",
                label="Biseau descendant",
                status="forming",
                confidence=0.65,
            ),
        ],
        levels=[Level(price=145.0, kind="support", strength=3)],
        divergence=Divergence(bullish=False, bearish=False, details=[]),
        events=[Event(date=date(2026, 1, 28), kind="earnings", label="Résultats")],
        stop=144.5,
        target=165.0,
        risk_reward=2.6,
        warnings=["Résultats dans 8 jours"],
    )
    defaults.update(overrides)
    return Signal(**defaults)


def test_format_message_contains_core_fields():
    sig = _sample_signal()
    msg = format_message(sig, today=date(2026, 1, 20))
    assert "AIR.PA" in msg
    assert "Airbus SE" in msg
    assert "CAC 40" in msg
    assert "Journalier" in msg
    assert "152.40" in msg
    assert "85/100" in msg
    assert "✅ Tendance MM200 &lt; MM50 &lt; MM30" in msg
    assert "❌ Volume en hausse" in msg
    assert "Double creux" in msg and "terminée" in msg
    assert "Biseau descendant" in msg and "en formation" in msg
    assert "Stop : 144.50" in msg
    assert "Objectif : 165.00" in msg
    assert "R:R 2.6" in msg
    assert "Résultats – 28/01/2026 (dans 8 j)" in msg
    assert "Résultats dans 8 jours" in msg
    assert "https://finance.yahoo.com/quote/AIR.PA" in msg


def test_format_message_escapes_html():
    inst = Instrument(
        ticker="A&B",
        name='Evil <script>alert("x")</script> & Co',
        index="sp500",
        region="usa",
        currency="USD",
    )
    sig = _sample_signal(
        instrument=inst,
        warnings=["Alerte <b>brute</b> & test"],
        events=[Event(date=date(2026, 1, 25), kind="earnings", label="Résultats <Q4>")],
    )
    msg = format_message(sig, today=date(2026, 1, 20))
    assert "<script>" not in msg
    assert "&lt;script&gt;" in msg
    assert "Evil &lt;script&gt;alert(&quot;x&quot;)&lt;/script&gt; &amp; Co" in msg
    assert "Alerte &lt;b&gt;brute&lt;/b&gt; &amp; test" in msg
    assert "Résultats &lt;Q4&gt;" in msg


def test_send_telegram_missing_env_returns_false(monkeypatch):
    monkeypatch.delenv("TELEGRAM_BOT_TOKEN", raising=False)
    monkeypatch.delenv("TELEGRAM_CHAT_ID", raising=False)
    with patch("scanner.notify.requests.post") as mock_post:
        assert send_telegram("Bonjour") is False
        mock_post.assert_not_called()


def test_send_telegram_disabled_in_cfg(monkeypatch):
    monkeypatch.setenv("TELEGRAM_BOT_TOKEN", "tok")
    monkeypatch.setenv("TELEGRAM_CHAT_ID", "123")
    with patch("scanner.notify.requests.post") as mock_post:
        assert send_telegram("Bonjour", cfg={"telegram": {"enabled": False}}) is False
        mock_post.assert_not_called()


def test_send_telegram_message_and_429_retry(monkeypatch):
    monkeypatch.setenv("TELEGRAM_BOT_TOKEN", "tok123")
    monkeypatch.setenv("TELEGRAM_CHAT_ID", "999")
    resp_429 = MagicMock(status_code=429)
    resp_429.json.return_value = {"ok": False, "parameters": {"retry_after": 2}}
    resp_ok = MagicMock(status_code=200)
    resp_ok.json.return_value = {"ok": True}

    with patch("scanner.notify.requests.post", side_effect=[resp_429, resp_ok]) as mock_post, \
            patch("scanner.notify.time.sleep") as mock_sleep:
        assert send_telegram("Salut") is True
        assert mock_post.call_count == 2
        assert "bottok123/sendMessage" in mock_post.call_args_list[0].args[0]
        mock_sleep.assert_called_once_with(2)


def test_send_telegram_photo_short_vs_long_caption(monkeypatch, tmp_path):
    monkeypatch.setenv("TELEGRAM_BOT_TOKEN", "tok")
    monkeypatch.setenv("TELEGRAM_CHAT_ID", "42")
    img = tmp_path / "chart.png"
    img.write_bytes(b"\x89PNG\r\n\x1a\n")

    ok = MagicMock(status_code=200)
    ok.json.return_value = {"ok": True}

    # Short text -> single sendPhoto call
    with patch("scanner.notify.requests.post", return_value=ok) as mock_post:
        assert send_telegram("Court message", image_path=str(img)) is True
        assert mock_post.call_count == 1
        assert mock_post.call_args.args[0].endswith("/sendPhoto")
        assert mock_post.call_args.kwargs["data"]["caption"] == "Court message"

    # Long text (>1024 chars) -> sendPhoto (short caption) + sendMessage (full text)
    long_text = "Ligne d'en-tête\n\n" + "\n".join(f"Critère {i} : détail assez long pour dépasser la limite" for i in range(40))
    assert len(long_text) > CAPTION_LIMIT
    with patch("scanner.notify.requests.post", return_value=ok) as mock_post:
        assert send_telegram(long_text, image_path=str(img)) is True
        assert mock_post.call_count == 2
        assert mock_post.call_args_list[0].args[0].endswith("/sendPhoto")
        assert len(mock_post.call_args_list[0].kwargs["data"]["caption"]) <= CAPTION_LIMIT
        assert mock_post.call_args_list[1].args[0].endswith("/sendMessage")
        assert "Critère 39" in mock_post.call_args_list[1].kwargs["data"]["text"]


def test_send_summary_respects_empty_and_max_signals(monkeypatch):
    monkeypatch.setenv("TELEGRAM_BOT_TOKEN", "tok")
    monkeypatch.setenv("TELEGRAM_CHAT_ID", "42")
    cfg = {"telegram": {"enabled": True, "send_empty_summary": False, "max_signals_per_run": 2}}

    with patch("scanner.notify.requests.post") as mock_post:
        assert send_summary([], {"region": "europe", "timeframe": "1d", "n_scanned": 40}, cfg) is False
        mock_post.assert_not_called()

    sigs = [
        _sample_signal(instrument=Instrument(f"T{i}.PA", f"Nom {i}", "cac40", "europe"), score=70 + i)
        for i in range(4)
    ]
    txt = format_summary(sigs, {"region": "europe", "timeframe": "1d", "n_scanned": 40}, cfg)
    assert "T3.PA" in txt
    assert "T2.PA" in txt
    assert "T0.PA" not in txt
    assert "et 2 autre(s)" in txt
