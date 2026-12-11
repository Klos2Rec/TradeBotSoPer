"""Persistent JSON state: notification cooldowns and signal history."""
from __future__ import annotations

import json
import logging
import os
import tempfile
from datetime import date, datetime
from typing import Any, Optional

import pandas as pd

from .models import Signal

log = logging.getLogger(__name__)

STATE_VERSION = 1
HISTORY_KEEP_DAYS = 90
DEFAULT_COOLDOWN = {"1d": 10, "1wk": 28}


def empty_state() -> dict:
    return {"version": STATE_VERSION, "last_notified": {}, "history": [], "last_run": {}}


def _to_date(d: Any) -> date:
    """Accept date, datetime, Timestamp, ISO string or None (=today)."""
    if d is None:
        return date.today()
    if isinstance(d, datetime):
        return d.date()
    if isinstance(d, date):
        return d
    ts = pd.Timestamp(d)
    return ts.date()


def _safe_date(d: Any) -> Optional[date]:
    try:
        return _to_date(d) if d not in (None, "") else None
    except (TypeError, ValueError):
        return None


def load_state(path: str) -> dict:
    """Load the JSON state; returns an empty state if missing or corrupt."""
    state = empty_state()
    if not path or not os.path.isfile(path):
        return state
    try:
        with open(path, "r", encoding="utf-8") as fh:
            data = json.load(fh)
    except (OSError, ValueError) as exc:
        log.warning("État illisible (%s) : %s – nouvel état", path, exc)
        return state
    if not isinstance(data, dict):
        return state
    state.update(data)
    if not isinstance(state.get("last_notified"), dict):
        state["last_notified"] = {}
    if not isinstance(state.get("history"), list):
        state["history"] = []
    if not isinstance(state.get("last_run"), dict):
        state["last_run"] = {}
    return state


def save_state(state: dict, path: str) -> None:
    """Atomically write the state as pretty JSON."""
    folder = os.path.dirname(os.path.abspath(path))
    os.makedirs(folder, exist_ok=True)
    fd, tmp = tempfile.mkstemp(prefix=".state-", suffix=".json", dir=folder)
    try:
        with os.fdopen(fd, "w", encoding="utf-8") as fh:
            json.dump(state, fh, ensure_ascii=False, indent=1, default=str)
        os.replace(tmp, path)
    except BaseException:
        try:
            os.remove(tmp)
        except OSError:
            pass
        raise


def cooldown_days(cfg: Optional[dict], timeframe: str) -> int:
    cd = ((cfg or {}).get("dedup", {}) or {}).get("cooldown_days", {}) or {}
    try:
        return int(cd.get(timeframe, DEFAULT_COOLDOWN.get(timeframe, 10)))
    except (TypeError, ValueError):
        return DEFAULT_COOLDOWN.get(timeframe, 10)


def should_notify(state: dict, signal: Signal, cfg: Optional[dict], today: Any = None) -> bool:
    """True unless the same ticker|timeframe was notified less than cooldown_days ago."""
    last = _safe_date((state.get("last_notified") or {}).get(signal.key))
    if last is None:
        return True
    elapsed = (_to_date(today) - last).days
    return elapsed >= cooldown_days(cfg, signal.timeframe)


def prune(state: dict, today: Any = None, keep_days: int = HISTORY_KEEP_DAYS) -> dict:
    """Drop history entries older than keep_days and stale cooldown entries."""
    t = _to_date(today)
    hist = []
    for h in state.get("history") or []:
        d = _safe_date(h.get("date") if isinstance(h, dict) else None)
        if d is not None and (t - d).days <= keep_days:
            hist.append(h)
    state["history"] = hist
    ln = {}
    for k, v in (state.get("last_notified") or {}).items():
        d = _safe_date(v)
        if d is not None and (t - d).days <= max(keep_days, 365):
            ln[k] = v
    state["last_notified"] = ln
    return state


def record(state: dict, signal: Signal, today: Any = None, notified: bool = True,
           keep_days: int = HISTORY_KEEP_DAYS) -> dict:
    """Record a signal in history (one entry per key and day) and update cooldown."""
    t = _to_date(today)
    iso = t.isoformat()
    entry = signal.to_dict()
    entry["key"] = signal.key
    entry["date"] = iso
    entry["notified"] = bool(notified)
    hist = [h for h in (state.get("history") or [])
            if not (isinstance(h, dict) and h.get("key") == signal.key and h.get("date") == iso)]
    hist.append(entry)
    state["history"] = hist
    if notified:
        state.setdefault("last_notified", {})[signal.key] = iso
    return prune(state, t, keep_days)


def history_since(state: dict, days: int, today: Any = None) -> list[dict]:
    """History entries of the last ``days`` days, newest first."""
    t = _to_date(today)
    out = []
    for h in state.get("history") or []:
        if not isinstance(h, dict):
            continue
        d = _safe_date(h.get("date"))
        if d is not None and 0 <= (t - d).days <= days:
            out.append(h)
    out.sort(key=lambda h: (h.get("date", ""), h.get("score") or 0), reverse=True)
    return out
