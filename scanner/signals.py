"""Signal evaluation engine (pure pandas / numpy, no I/O)."""
from __future__ import annotations

from typing import Any, Optional

import numpy as np
import pandas as pd

from .divergence import detect_divergences
from .indicators import add_indicators, bars_since_mom_cross, sma
from .levels import key_levels
from .models import Event, Instrument, Pattern, Signal, Timeframe
from .patterns import detect_reversal_patterns

# Approximate static conversion rates to EUR (used only for liquidity threshold).
FX_TO_EUR: dict[str, float] = {
    "EUR": 1.0,
    "USD": 0.92,
    "GBP": 1.17,
    "GBp": 0.0117,  # London prices in pence (1/100 GBP)
    "GBX": 0.0117,
    "JPY": 0.0062,
    "HKD": 0.118,
    "CHF": 1.05,
    "SEK": 0.088,
    "DKK": 0.134,
    "NOK": 0.086,
}

_SUFFIX_CURRENCY: dict[str, str] = {
    ".L": "GBp",
    ".T": "JPY",
    ".HK": "HKD",
    ".SW": "CHF",
    ".ST": "SEK",
    ".CO": "DKK",
    ".OL": "NOK",
    ".PA": "EUR",
    ".DE": "EUR",
    ".AS": "EUR",
    ".MI": "EUR",
    ".MC": "EUR",
    ".BR": "EUR",
    ".HE": "EUR",
    ".VI": "EUR",
    ".LS": "EUR",
    ".IR": "EUR",
}


def _get_tf(value: Any, timeframe: str, default: Any) -> Any:
    if isinstance(value, dict):
        return value.get(timeframe, value.get("1d", default))
    return default if value is None else value


def _fx_rate_to_eur(instrument: Instrument) -> float:
    """Return multiplier converting instrument's native price currency to EUR."""
    ticker = instrument.ticker or ""
    # Yahoo Finance quotes London (.L) equities in pence (GBp).
    if ticker.endswith(".L"):
        return FX_TO_EUR["GBp"]
    cur = (instrument.currency or "").strip()
    if cur in FX_TO_EUR:
        return FX_TO_EUR[cur]
    if cur.upper() in FX_TO_EUR:
        return FX_TO_EUR[cur.upper()]
    for suffix, inferred in _SUFFIX_CURRENCY.items():
        if ticker.endswith(suffix):
            return FX_TO_EUR[inferred]
    if instrument.region in ("usa", "crypto"):
        return FX_TO_EUR["USD"]
    return 1.0


def _weekly_trend_ok(weekly_df: Optional[pd.DataFrame], timeframe: str) -> bool:
    """Weekly uptrend check (only applicable for daily signals when weekly_df is given)."""
    if timeframe != "1d" or weekly_df is None or len(weekly_df) < 50:
        return True
    close = weekly_df["Close"].astype(float)
    s30 = weekly_df["sma30"].astype(float) if "sma30" in weekly_df.columns else sma(close, 30)
    s50 = weekly_df["sma50"].astype(float) if "sma50" in weekly_df.columns else sma(close, 50)
    c_last = float(close.iloc[-1])
    v30 = float(s30.iloc[-1])
    v50 = float(s50.iloc[-1])
    if not (np.isfinite(c_last) and np.isfinite(v30) and np.isfinite(v50)):
        return True
    return bool(c_last > v30 and v30 > v50)


def _market_regime_ok(market_df: Optional[pd.DataFrame]) -> bool:
    """Market index above its SMA200 (True when not provided or too short)."""
    if market_df is None or len(market_df) < 200:
        return True
    close = market_df["Close"].astype(float)
    s200 = market_df["sma200"].astype(float) if "sma200" in market_df.columns else sma(close, 200)
    c_last = float(close.iloc[-1])
    v200 = float(s200.iloc[-1])
    if not (np.isfinite(c_last) and np.isfinite(v200)):
        return True
    return bool(c_last > v200)


def _suggest_stop_target(
    close: float,
    atr_val: float,
    patterns: list[Pattern],
    levels: list[Any],
    cfg: dict[str, Any],
) -> tuple[Optional[float], Optional[float], Optional[float]]:
    """Compute suggested stop, target and risk/reward ratio."""
    mult = float(((cfg or {}).get("risk", {}) or {}).get("atr_stop_mult", 2.0))
    candidates: list[float] = []
    if np.isfinite(atr_val) and atr_val > 0:
        atr_stop = close - mult * atr_val
        if 0 < atr_stop < close:
            candidates.append(float(atr_stop))
    if patterns and patterns[0].points:
        pat_low = min(float(p) for _, p in patterns[0].points)
        if 0 < pat_low < close:
            candidates.append(pat_low)
    stop: Optional[float] = max(candidates) if candidates else None

    target: Optional[float] = None
    for pat in patterns:
        if pat.target is not None and np.isfinite(pat.target) and pat.target > close:
            target = float(pat.target)
            break
    if target is None:
        above = [float(lv.price) for lv in levels if np.isfinite(lv.price) and lv.price > close]
        if above:
            target = min(above)

    rr: Optional[float] = None
    if stop is not None and target is not None and stop < close < target:
        rr = round((target - close) / (close - stop), 2)
    return stop, target, rr


def evaluate(
    instrument: Instrument,
    df: pd.DataFrame,
    timeframe: Timeframe,
    cfg: dict[str, Any],
    events: Optional[list[Event]] = None,
    weekly_df: Optional[pd.DataFrame] = None,
    market_df: Optional[pd.DataFrame] = None,
) -> Optional[Signal]:
    """Evaluate all configured criteria for one instrument on one timeframe.

    Returns ``None`` when ``df`` does not contain enough valid data to compute
    the required moving averages and oscillators.
    """
    if df is None or len(df) == 0:
        return None

    ind_df = add_indicators(df, cfg, timeframe)
    last = ind_df.iloc[-1]
    close = float(last["Close"])
    sma30 = float(last.get("sma30", np.nan))
    sma50 = float(last.get("sma50", np.nan))
    sma200 = float(last.get("sma200", np.nan))
    rsi_val = float(last.get("rsi", np.nan))
    mom_val = float(last.get("mom", np.nan))
    atr_val = float(last.get("atr", np.nan))
    vol_ratio = float(last.get("vol_ratio", np.nan))
    value_avg = float(last.get("value_avg", np.nan))

    if not all(np.isfinite(x) for x in (close, sma30, sma50, sma200, rsi_val, mom_val)) or close <= 0:
        return None

    crit_cfg = (cfg or {}).get("criteria", {}) or {}
    bars_cross = bars_since_mom_cross(ind_df)

    # 1. Trend MA order: SMA200 < SMA50 < SMA30
    trend_ok = bool(sma200 < sma50 < sma30)

    # 2. RSI range
    rsi_c = crit_cfg.get("rsi_range", {}) or {}
    rsi_min = float(rsi_c.get("min", 30.0))
    rsi_max = float(rsi_c.get("max", 50.0))
    rsi_ok = bool(rsi_min <= rsi_val <= rsi_max)

    # 3. Momentum cross above 0 within max_bars_since_cross
    mom_c = crit_cfg.get("momentum_cross", {}) or {}
    max_bars = int(mom_c.get("max_bars_since_cross", 3))
    mom_ok = bool(bars_cross is not None and bars_cross <= max_bars)

    # 4. Liquidity (average daily traded value converted to EUR)
    liq_thresholds = (cfg or {}).get("liquidity_min_value", {}) or {}
    min_liq = float(liq_thresholds.get(instrument.region, 2_000_000.0))
    rate = _fx_rate_to_eur(instrument)
    if np.isfinite(value_avg):
        value_eur = value_avg * rate
        if timeframe == "1wk":
            value_eur /= 7.0 if instrument.region == "crypto" else 5.0
        liq_ok = bool(value_eur >= min_liq)
    else:
        liq_ok = False

    # 5. Volume confirmation: max vol_ratio since momentum cross >= ratio[timeframe]
    vol_c = crit_cfg.get("volume_confirmation", {}) or {}
    min_vol_ratio = float(_get_tf(vol_c.get("ratio"), timeframe, 1.2 if timeframe == "1d" else 1.0))
    if bars_cross is not None:
        win = ind_df["vol_ratio"].iloc[-(bars_cross + 1):].to_numpy(dtype=float)
        finite_win = win[np.isfinite(win)]
        max_vr = float(finite_win.max()) if len(finite_win) > 0 else np.nan
        vol_ok = bool(np.isfinite(max_vr) and max_vr >= min_vol_ratio)
    else:
        vol_ok = bool(np.isfinite(vol_ratio) and vol_ratio >= min_vol_ratio)

    # 6. No divergence (neither bullish nor bearish)
    divergence = detect_divergences(ind_df, cfg, timeframe)
    no_div_ok = bool(not divergence.bullish and not divergence.bearish)

    # 7. Reversal pattern (completed or forming)
    patterns = detect_reversal_patterns(ind_df, cfg, timeframe)
    pattern_ok = bool(len(patterns) > 0)

    # 8. Weekly trend (daily signals only)
    weekly_ok = _weekly_trend_ok(weekly_df, timeframe)

    # 9. Market regime (index > SMA200)
    market_ok = _market_regime_ok(market_df)

    criteria: dict[str, bool] = {
        "trend_ma_order": trend_ok,
        "rsi_range": rsi_ok,
        "momentum_cross": mom_ok,
        "liquidity": liq_ok,
        "volume_confirmation": vol_ok,
        "no_divergence": no_div_ok,
        "reversal_pattern": pattern_ok,
        "weekly_trend": weekly_ok,
        "market_regime": market_ok,
    }

    # Score: weighted sum normalized to 0..100 + small pattern confidence bonus.
    total_weight = sum(
        float(c.get("weight", 0))
        for c in crit_cfg.values()
        if isinstance(c, dict) and float(c.get("weight", 0)) > 0
    )
    if total_weight > 0:
        earned = sum(
            float(c.get("weight", 0))
            for k, c in crit_cfg.items()
            if isinstance(c, dict) and float(c.get("weight", 0)) > 0 and criteria.get(k, False)
        )
        score = 100.0 * earned / total_weight
    else:
        score = 0.0

    if patterns:
        score += 5.0 * float(patterns[0].confidence)
    score = round(float(np.clip(score, 0.0, 100.0)), 1)

    # Warnings & earnings handling
    asof = pd.Timestamp(ind_df.index[-1])
    asof_date = asof.date()
    warnings: list[str] = []
    if not market_ok:
        warnings.append("Indice de référence sous sa MM200 (marché baissier)")

    ev_list = list(events or [])
    warn_days = int((cfg or {}).get("earnings_warning_days", 5))
    exclude_earnings = bool((cfg or {}).get("earnings_exclude", False))
    earnings_blocked = False
    for ev in ev_list:
        if ev.kind == "earnings":
            delta = (ev.date - asof_date).days
            if 0 <= delta <= warn_days:
                if delta == 0:
                    warnings.append("Résultats aujourd'hui")
                elif delta == 1:
                    warnings.append("Résultats dans 1 jour")
                else:
                    warnings.append(f"Résultats dans {delta} jours")
                if exclude_earnings:
                    earnings_blocked = True

    all_required = all(
        criteria.get(k, False)
        for k, c in crit_cfg.items()
        if isinstance(c, dict) and bool(c.get("required", False))
    )
    min_score = float((cfg or {}).get("min_score", 60.0))
    passed = bool(all_required and score >= min_score and not earnings_blocked)

    levels = key_levels(ind_df, cfg, timeframe)
    stop, target, risk_reward = _suggest_stop_target(close, atr_val, patterns, levels, cfg)

    values: dict[str, float] = {
        "sma30": sma30,
        "sma50": sma50,
        "sma200": sma200,
        "rsi": rsi_val,
        "mom": mom_val,
        "vol_ratio": vol_ratio,
        "value_avg": value_avg,
        "atr": atr_val,
        "bars_since_cross": float(bars_cross) if bars_cross is not None else float("nan"),
    }

    return Signal(
        instrument=instrument,
        timeframe=timeframe,
        asof=asof,
        close=close,
        score=score,
        passed=passed,
        criteria=criteria,
        values=values,
        patterns=patterns,
        levels=levels,
        divergence=divergence,
        events=ev_list,
        stop=stop,
        target=target,
        risk_reward=risk_reward,
        warnings=warnings,
    )
