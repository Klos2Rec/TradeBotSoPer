"""Unit tests for scanner.config and scanner.main (no network)."""
from __future__ import annotations

import copy
import sys
from pathlib import Path
from types import SimpleNamespace

import pandas as pd
import pytest
import yaml

from scanner import config as cfg_mod
from scanner import main as main_mod
from scanner.config import ConfigError, load_config, resolve_path, validate_config
from scanner.models import Instrument, Signal


# ------------------------------------------------------------ config tests --
def test_load_real_config():
    cfg = load_config("config.yaml")
    assert cfg["min_score"] == 60
    assert "cac40" in cfg["indices"]
    assert cfg["paths"]["state_file"] == "state/signals.json"
    assert Path(cfg["_root"]).is_dir()
    assert Path(cfg["_config_path"]).is_file()


def test_resolve_path(base_config):
    rel = resolve_path(base_config, "state/signals.json")
    assert rel.is_absolute()
    assert rel.name == "signals.json"
    assert rel.parent.name == "state"

    abs_in = Path(base_config["_root"]) / "custom.txt"
    assert resolve_path(base_config, abs_in) == abs_in


def test_load_config_missing_file(tmp_path):
    with pytest.raises(ConfigError, match="introuvable"):
        load_config(tmp_path / "does_not_exist.yaml")


def test_load_config_bad_yaml(tmp_path):
    bad = tmp_path / "bad.yaml"
    bad.write_text("indices: [unclosed\n", encoding="utf-8")
    with pytest.raises(ConfigError, match="YAML"):
        load_config(bad)


def test_validate_config_non_dict():
    errors = validate_config(["not", "a", "dict"])
    assert errors and "dictionnaire" in errors[0]


def test_validate_config_missing_section(base_config):
    broken = copy.deepcopy(base_config)
    del broken["criteria"]
    errors = validate_config(broken)
    assert any("criteria" in e for e in errors)


def test_validate_config_invalid_region(base_config):
    broken = copy.deepcopy(base_config)
    broken["indices"]["cac40"]["region"] = "mars"
    errors = validate_config(broken)
    assert any("région invalide" in e for e in errors)


def test_validate_config_invalid_rsi_range(base_config):
    broken = copy.deepcopy(base_config)
    broken["criteria"]["rsi_range"]["min"] = 60
    broken["criteria"]["rsi_range"]["max"] = 50
    errors = validate_config(broken)
    assert any("rsi_range" in e for e in errors)


def test_validate_config_invalid_min_score(base_config):
    broken = copy.deepcopy(base_config)
    broken["min_score"] = 150
    errors = validate_config(broken)
    assert any("min_score" in e for e in errors)

    broken2 = copy.deepcopy(base_config)
    broken2["min_score"] = True
    errors2 = validate_config(broken2)
    assert any("min_score" in e for e in errors2)


def test_validate_config_invalid_sma_and_cooldown(base_config):
    broken = copy.deepcopy(base_config)
    broken["indicators"]["sma"] = [30, -5]
    broken["dedup"]["cooldown_days"] = {"1d": 10}
    errors = validate_config(broken)
    assert any("sma" in e for e in errors)
    assert any("cooldown_days" in e for e in errors)


def test_load_config_applies_defaults(tmp_path, base_config):
    minimal = copy.deepcopy(base_config)
    minimal.pop("_root", None)
    minimal.pop("_config_path", None)
    minimal.pop("extra_tickers", None)
    minimal["paths"] = {}
    p = tmp_path / "config.yaml"
    p.write_text(yaml.safe_dump(minimal), encoding="utf-8")

    loaded = load_config(p)
    assert loaded["paths"]["state_file"] == "state/signals.json"
    assert loaded["extra_tickers"] == {}
    assert loaded["_root"] == str(tmp_path.resolve())


# -------------------------------------------------------------- main tests --
def test_parse_args_defaults_and_flags():
    a = main_mod.parse_args([])
    assert a.region == "all"
    assert a.timeframe == "1d"
    assert a.dry_run is False
    assert a.no_report is False

    b = main_mod.parse_args([
        "--region", "europe",
        "--timeframe", "1wk",
        "--indices", "cac40,dax40",
        "--tickers", "AIR.PA,AAPL",
        "--dry-run",
        "--no-report",
    ])
    assert b.region == "europe"
    assert b.timeframe == "1wk"
    assert b.indices == "cac40,dax40"
    assert b.tickers == "AIR.PA,AAPL"
    assert b.dry_run is True
    assert b.no_report is True


def test_guess_region_and_instruments_from_tickers():
    assert main_mod.guess_region("AAPL") == "usa"
    assert main_mod.guess_region("AIR.PA") == "europe"
    assert main_mod.guess_region("7203.T") == "asia"
    assert main_mod.guess_region("0700.HK") == "asia"

    insts = main_mod.instruments_from_tickers(["air.pa", "AIR.PA", "AAPL"], "all")
    assert [i.ticker for i in insts] == ["AIR.PA", "AAPL"]
    assert insts[0].region == "europe"
    assert insts[1].region == "usa"


def test_safe_filename_and_chart_path(base_config, sample_signal):
    assert main_mod.safe_filename("BRK/B:TEST") == "BRK_B_TEST"
    path = main_mod.chart_path_for(base_config, sample_signal)
    assert path == "docs/charts/AIR.PA_1d.png"


def test_run_end_to_end_mocked(monkeypatch, tmp_path, base_config, sample_ohlcv, sample_signal):
    """Verify full run() orchestration with stubbed sibling modules."""
    cfg = copy.deepcopy(base_config)
    cfg["paths"] = {
        "cache_dir": str(tmp_path / "cache"),
        "universe_dir": str(tmp_path / "universe"),
        "state_file": str(tmp_path / "state" / "signals.json"),
        "charts_dir": str(tmp_path / "docs" / "charts"),
    }
    cfg["report"]["output_dir"] = str(tmp_path / "docs")

    inst_ok = sample_signal.instrument
    inst_err = Instrument(ticker="ERR.PA", name="Err", index="cac40", region="europe")

    calls: dict[str, int] = {
        "events": 0,
        "chart": 0,
        "send": 0,
        "record": 0,
        "save": 0,
        "report": 0,
        "summary": 0,
    }

    fake_universe = SimpleNamespace(
        load_universe=lambda c, region=None, indices=None: [inst_ok, inst_err]
    )
    fake_data = SimpleNamespace(
        fetch_ohlcv=lambda tickers, tf, c: {t: sample_ohlcv for t in tickers},
        fetch_index=lambda ticker, tf, c: sample_ohlcv,
    )

    def fake_evaluate(inst, df, tf, c, events=None, weekly_df=None, market_df=None):
        if inst.ticker == "ERR.PA":
            raise RuntimeError("boom")
        sig = copy.deepcopy(sample_signal)
        sig.events = events or []
        return sig

    fake_signals = SimpleNamespace(evaluate=fake_evaluate)
    fake_events = SimpleNamespace(
        get_events=lambda t, horizon_days=120: (calls.__setitem__("events", calls["events"] + 1) or [])
    )
    fake_indicators = SimpleNamespace(add_indicators=lambda df, c, tf: df)

    def fake_render(sig, df, path, bars=160):
        calls["chart"] += 1
        Path(path).parent.mkdir(parents=True, exist_ok=True)
        Path(path).write_bytes(b"PNG")
        return path

    fake_chart = SimpleNamespace(render_chart=fake_render)
    fake_notify = SimpleNamespace(
        format_message=lambda sig: f"<b>{sig.instrument.ticker}</b>",
        send_telegram=lambda text, image_path=None, cfg=None: (calls.__setitem__("send", calls["send"] + 1) or True),
        send_summary=lambda sigs, info, c: calls.__setitem__("summary", calls["summary"] + 1),
    )
    fake_state = SimpleNamespace(
        load_state=lambda p: {},
        save_state=lambda st, p: calls.__setitem__("save", calls["save"] + 1),
        should_notify=lambda st, sig, c, today: True,
        record=lambda st, sig, today: calls.__setitem__("record", calls["record"] + 1),
    )
    fake_report = SimpleNamespace(
        write_report=lambda sigs, st, c, info: (calls.__setitem__("report", calls["report"] + 1) or "docs/index.html")
    )

    import scanner as pkg

    for name, mod in [
        ("universe", fake_universe),
        ("data", fake_data),
        ("events", fake_events),
        ("signals", fake_signals),
        ("indicators", fake_indicators),
        ("chart", fake_chart),
        ("notify", fake_notify),
        ("state", fake_state),
        ("report", fake_report),
    ]:
        monkeypatch.setitem(sys.modules, f"scanner.{name}", mod)
        monkeypatch.setattr(pkg, name, mod, raising=False)

    args = main_mod.parse_args(["--region", "europe", "--timeframe", "1d"])
    code, info = main_mod.run(args, cfg)

    assert code == main_mod.EXIT_OK
    assert info["n_universe"] == 2
    assert info["n_scanned"] == 2
    assert info["n_errors"] == 1
    assert info["n_signals"] == 1
    assert info["n_notified"] == 1
    assert calls == {
        "events": 1,
        "chart": 1,
        "send": 1,
        "record": 1,
        "save": 1,
        "report": 1,
        "summary": 1,
    }


def test_run_dry_run_skips_telegram_and_state(monkeypatch, tmp_path, base_config, sample_ohlcv, sample_signal, capsys):
    cfg = copy.deepcopy(base_config)
    cfg["paths"]["charts_dir"] = str(tmp_path / "charts")

    sent = {"telegram": 0, "save": 0, "record": 0}
    import scanner as pkg

    stubs = {
        "universe": SimpleNamespace(load_universe=lambda c, region=None, indices=None: [sample_signal.instrument]),
        "data": SimpleNamespace(
            fetch_ohlcv=lambda tickers, tf, c: {t: sample_ohlcv for t in tickers},
            fetch_index=lambda ticker, tf, c: sample_ohlcv,
        ),
        "events": SimpleNamespace(get_events=lambda t, horizon_days=120: []),
        "signals": SimpleNamespace(evaluate=lambda *a, **kw: copy.deepcopy(sample_signal)),
        "indicators": SimpleNamespace(add_indicators=lambda df, c, tf: df),
        "chart": SimpleNamespace(render_chart=lambda sig, df, path, bars=160: path),
        "notify": SimpleNamespace(
            format_message=lambda sig: "MSG_TEST",
            send_telegram=lambda *a, **kw: sent.__setitem__("telegram", sent["telegram"] + 1) or True,
            send_summary=lambda *a, **kw: sent.__setitem__("telegram", sent["telegram"] + 1),
        ),
        "state": SimpleNamespace(
            load_state=lambda p: {},
            save_state=lambda st, p: sent.__setitem__("save", sent["save"] + 1),
            should_notify=lambda st, sig, c, today: True,
            record=lambda st, sig, today: sent.__setitem__("record", sent["record"] + 1),
        ),
        "report": SimpleNamespace(write_report=lambda *a, **kw: "docs/index.html"),
    }
    for name, mod in stubs.items():
        monkeypatch.setitem(sys.modules, f"scanner.{name}", mod)
        monkeypatch.setattr(pkg, name, mod, raising=False)

    args = main_mod.parse_args(["--region", "europe", "--timeframe", "1d", "--dry-run", "--no-report"])
    code, info = main_mod.run(args, cfg)

    assert code == main_mod.EXIT_OK
    assert sent == {"telegram": 0, "save": 0, "record": 0}
    captured = capsys.readouterr()
    assert "MSG_TEST" in captured.out
    assert "[dry-run]" in captured.out


def test_run_empty_universe_returns_fatal(monkeypatch, base_config):
    import scanner as pkg

    stubs = {
        "universe": SimpleNamespace(load_universe=lambda *a, **kw: []),
        "data": SimpleNamespace(fetch_ohlcv=lambda *a, **kw: {}, fetch_index=lambda *a, **kw: None),
        "events": SimpleNamespace(get_events=lambda *a, **kw: []),
        "signals": SimpleNamespace(evaluate=lambda *a, **kw: None),
        "chart": SimpleNamespace(render_chart=lambda *a, **kw: ""),
        "notify": SimpleNamespace(format_message=lambda *a, **kw: "", send_telegram=lambda *a, **kw: True, send_summary=lambda *a, **kw: None),
        "state": SimpleNamespace(load_state=lambda *a, **kw: {}, save_state=lambda *a, **kw: None, should_notify=lambda *a, **kw: True, record=lambda *a, **kw: None),
        "report": SimpleNamespace(write_report=lambda *a, **kw: ""),
    }
    for name, mod in stubs.items():
        monkeypatch.setitem(sys.modules, f"scanner.{name}", mod)
        monkeypatch.setattr(pkg, name, mod, raising=False)

    args = main_mod.parse_args(["--region", "europe", "--timeframe", "1d"])
    code, info = main_mod.run(args, base_config)
    assert code == main_mod.EXIT_FATAL
    assert info["n_universe"] == 0
