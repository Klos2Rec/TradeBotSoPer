"""Configuration loading and validation.

``load_config()`` reads ``config.yaml`` (YAML, safe loader), checks that the
sections every module relies on are present, and records the repository root
so that relative paths (``paths.*``, ``report.output_dir``) can be resolved.

Path policy: the values under ``paths`` are kept *relative* in the returned
dict (so that nothing machine specific ends up in committed state/report
files). ``main.run()`` changes the working directory to the repository root,
so relative paths work everywhere. Use ``resolve_path(cfg, rel)`` when an
absolute path is needed.
"""
from __future__ import annotations

import os
from pathlib import Path
from typing import Any

import yaml

TIMEFRAMES = ("1d", "1wk")
REGIONS = ("europe", "usa", "asia", "crypto")
CORE_REGIONS = ("europe", "usa", "asia")

# Package directory -> repository root is its parent.
PACKAGE_DIR = Path(__file__).resolve().parent
REPO_ROOT = PACKAGE_DIR.parent

REQUIRED_SECTIONS = (
    "indices",
    "market_index",
    "data",
    "indicators",
    "criteria",
    "min_score",
    "liquidity_min_value",
    "patterns",
    "levels",
    "risk",
    "telegram",
    "dedup",
    "report",
    "paths",
)

DEFAULT_PATHS = {
    "cache_dir": "data/cache",
    "universe_dir": "data/universe",
    "state_file": "state/signals.json",
    "charts_dir": "docs/charts",
}


class ConfigError(ValueError):
    """Raised when config.yaml is missing or invalid (message in French)."""


def _find_config(path: str | os.PathLike) -> Path:
    p = Path(path)
    if p.is_absolute():
        return p
    if p.exists():
        return p.resolve()
    candidate = REPO_ROOT / p
    return candidate


def validate_config(cfg: Any) -> list[str]:
    """Return a list of French error messages (empty list = valid)."""
    errors: list[str] = []
    if not isinstance(cfg, dict):
        return ["Le fichier de configuration doit contenir un dictionnaire YAML."]

    for section in REQUIRED_SECTIONS:
        if section not in cfg:
            errors.append(f"Section manquante : '{section}'.")

    indices = cfg.get("indices")
    if isinstance(indices, dict):
        for key, idx in indices.items():
            if not isinstance(idx, dict):
                errors.append(f"Indice '{key}' : doit être un dictionnaire.")
                continue
            if idx.get("region") not in REGIONS:
                errors.append(
                    f"Indice '{key}' : région invalide '{idx.get('region')}' "
                    f"(attendu : {', '.join(REGIONS)})."
                )
    elif "indices" in cfg:
        errors.append("'indices' doit être un dictionnaire.")

    criteria = cfg.get("criteria")
    if isinstance(criteria, dict):
        for key, crit in criteria.items():
            if not isinstance(crit, dict):
                errors.append(f"Critère '{key}' : doit être un dictionnaire.")
                continue
            if not isinstance(crit.get("required", False), bool):
                errors.append(f"Critère '{key}' : 'required' doit valoir true ou false.")
            w = crit.get("weight", 0)
            if not isinstance(w, (int, float)) or isinstance(w, bool) or w < 0:
                errors.append(f"Critère '{key}' : 'weight' doit être un nombre >= 0.")
        rsi = criteria.get("rsi_range")
        if isinstance(rsi, dict) and "min" in rsi and "max" in rsi:
            try:
                if float(rsi["min"]) >= float(rsi["max"]):
                    errors.append("Critère 'rsi_range' : 'min' doit être inférieur à 'max'.")
            except (TypeError, ValueError):
                errors.append("Critère 'rsi_range' : 'min' et 'max' doivent être des nombres.")
    elif "criteria" in cfg:
        errors.append("'criteria' doit être un dictionnaire.")

    ms = cfg.get("min_score")
    if "min_score" in cfg and (
        not isinstance(ms, (int, float)) or isinstance(ms, bool) or not 0 <= ms <= 100
    ):
        errors.append("'min_score' doit être un nombre entre 0 et 100.")

    sma = (cfg.get("indicators") or {}).get("sma") if isinstance(cfg.get("indicators"), dict) else None
    if sma is not None and (not isinstance(sma, list) or not all(isinstance(n, int) and n > 0 for n in sma)):
        errors.append("'indicators.sma' doit être une liste d'entiers positifs.")

    liq = cfg.get("liquidity_min_value")
    if isinstance(liq, dict):
        for r in CORE_REGIONS:
            if r not in liq:
                errors.append(f"'liquidity_min_value' : région '{r}' manquante.")

    dedup = cfg.get("dedup")
    if isinstance(dedup, dict):
        cd = dedup.get("cooldown_days", {})
        if not isinstance(cd, dict) or any(tf not in cd for tf in TIMEFRAMES):
            errors.append("'dedup.cooldown_days' doit définir '1d' et '1wk'.")

    return errors


def load_config(path: str | os.PathLike = "config.yaml") -> dict:
    """Load, validate and return the configuration dict.

    Adds two private keys: ``_root`` (absolute repo root, str) and
    ``_config_path`` (absolute path of the file read, str).
    Raises ``ConfigError`` (French message) on any problem.
    """
    cfg_path = _find_config(path)
    if not cfg_path.exists():
        raise ConfigError(f"Fichier de configuration introuvable : {cfg_path}")
    try:
        with open(cfg_path, "r", encoding="utf-8") as fh:
            cfg = yaml.safe_load(fh)
    except yaml.YAMLError as exc:
        raise ConfigError(f"Erreur de syntaxe YAML dans {cfg_path.name} : {exc}") from exc

    errors = validate_config(cfg)
    if errors:
        raise ConfigError(
            "Configuration invalide :\n- " + "\n- ".join(errors)
        )

    # Defaults for optional keys.
    paths = cfg.setdefault("paths", {}) or {}
    cfg["paths"] = paths
    for k, v in DEFAULT_PATHS.items():
        paths.setdefault(k, v)
    cfg.setdefault("extra_tickers", {})
    cfg.setdefault("universe_cache_days", 7)
    cfg.setdefault("earnings_warning_days", 5)
    cfg.setdefault("earnings_exclude", False)

    # Repo root: the directory containing config.yaml.
    root = cfg_path.resolve().parent
    cfg["_root"] = str(root)
    cfg["_config_path"] = str(cfg_path.resolve())
    return cfg


def resolve_path(cfg: dict, rel: str | os.PathLike) -> Path:
    """Absolute path for ``rel`` (relative to the repository root)."""
    p = Path(rel)
    if p.is_absolute():
        return p
    return Path(cfg.get("_root", REPO_ROOT)) / p
