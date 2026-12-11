"""Command line orchestration of a scan run.

Usage::

    python -m scanner --region europe --timeframe 1d
    python -m scanner --region all --timeframe 1wk
    python -m scanner --tickers AIR.PA,AAPL --timeframe 1d --dry-run

Flow
----
1. load the universe (or the explicit ``--tickers``),
2. download OHLCV for every ticker and the market index of each region,
3. technical evaluation of every instrument (errors are logged per ticker),
4. for the candidates that passed (only those, to save Yahoo calls): fetch
   weekly data (daily scans, for the weekly-trend criterion) and corporate
   events, then evaluate again,
5. sort by score, render charts, send Telegram alerts for signals that are
   not in cooldown, record them in the state file,
6. save state, write the HTML report, send the summary.

The exit code is 0 even with partial errors (some tickers failing); it is
non-zero only on fatal errors (invalid config, empty universe, no data at all).
"""
from __future__ import annotations

import argparse
import logging
import os
import re
import sys
import time
from datetime import date
from typing import Any, Optional

from scanner.config import ConfigError, REGIONS, TIMEFRAMES, load_config
from scanner.models import Instrument, Signal

log = logging.getLogger("scanner")

EXIT_OK = 0
EXIT_FATAL = 1
EXIT_CONFIG = 2


# --------------------------------------------------------------------- CLI --
def parse_args(argv: Optional[list[str]] = None) -> argparse.Namespace:
    p = argparse.ArgumentParser(
        prog="python -m scanner",
        description="Scanner d'actions : tendance MM, RSI, momentum, figures de retournement.",
    )
    p.add_argument("--region", default="all", choices=list(REGIONS) + ["all"],
                   help="Région à scanner (défaut : all).")
    p.add_argument("--timeframe", default="1d", choices=list(TIMEFRAMES),
                   help="Unité de temps : 1d (journalier) ou 1wk (hebdomadaire).")
    p.add_argument("--indices", default="",
                   help="Liste d'indices séparés par des virgules (ex. cac40,dax40).")
    p.add_argument("--tickers", default="",
                   help="Liste de tickers Yahoo séparés par des virgules (ex. AIR.PA,AAPL).")
    p.add_argument("--dry-run", action="store_true",
                   help="N'envoie rien sur Telegram et ne modifie pas l'état ; affiche les messages.")
    p.add_argument("--no-report", action="store_true", help="Ne pas générer le rapport HTML.")
    p.add_argument("--config", default="config.yaml", help="Chemin du fichier de configuration.")
    p.add_argument("-v", "--verbose", action="store_true", help="Journal détaillé (DEBUG).")
    return p.parse_args(argv)


def _split_list(s: Optional[str]) -> list[str]:
    if not s:
        return []
    return [x.strip() for x in str(s).replace(";", ",").split(",") if x.strip()]


def setup_logging(verbose: bool = False) -> None:
    logging.basicConfig(
        level=logging.DEBUG if verbose else logging.INFO,
        format="%(asctime)s %(levelname)-7s %(name)s: %(message)s",
        datefmt="%H:%M:%S",
    )
    # Quieten chatty libraries.
    for noisy in ("yfinance", "urllib3", "matplotlib", "PIL", "peewee"):
        logging.getLogger(noisy).setLevel(logging.WARNING)


# ---------------------------------------------------------------- helpers --
def guess_region(ticker: str) -> str:
    """Best-effort region from a Yahoo ticker suffix (for --tickers)."""
    t = ticker.upper()
    if t.endswith(("-USD", "-EUR", "-USDT", "-BTC")):
        return "crypto"
    if t.endswith((".T", ".HK", ".SS", ".SZ", ".KS", ".TW", ".SI", ".AX")):
        return "asia"
    if "." not in t or t.endswith((".TO", ".V")):
        return "usa"
    return "europe"


def instruments_from_tickers(tickers: list[str], region: str) -> list[Instrument]:
    out: list[Instrument] = []
    seen: set[str] = set()
    for t in tickers:
        t = t.strip().upper()
        if not t or t in seen:
            continue
        seen.add(t)
        r = guess_region(t)
        if region != "all" and r != region:
            # The user asked explicitly for this ticker: keep it, trust them.
            log.debug("Ticker %s : région devinée %s (≠ %s)", t, r, region)
        out.append(Instrument(ticker=t, name=t, index="manuel", region=r))  # type: ignore[arg-type]
    return out


def safe_filename(s: str) -> str:
    return re.sub(r"[^A-Za-z0-9._-]+", "_", s)


def chart_path_for(cfg: dict, signal: Signal) -> str:
    charts_dir = (cfg.get("paths") or {}).get("charts_dir", "docs/charts")
    name = f"{safe_filename(signal.instrument.ticker)}_{signal.timeframe}.png"
    return os.path.join(charts_dir, name).replace("\\", "/")


def _evaluate_one(signals_mod, inst: Instrument, df, timeframe: str, cfg: dict,
                  events=None, weekly_df=None, market_df=None) -> Optional[Signal]:
    return signals_mod.evaluate(inst, df, timeframe, cfg, events=events,
                                weekly_df=weekly_df, market_df=market_df)


# -------------------------------------------------------------------- run --
def run(args: argparse.Namespace, cfg: dict) -> tuple[int, dict[str, Any]]:
    """Execute one scan. Returns (exit_code, run_info)."""
    # Imported lazily so that `--help` and config errors work without heavy deps.
    from scanner import chart, data, events as events_mod, notify, report, signals, state as state_mod, universe

    t0 = time.time()
    tf = args.timeframe
    region = args.region
    today = date.today()
    run_info: dict[str, Any] = {
        "region": region,
        "timeframe": tf,
        "date": today.isoformat(),
        "dry_run": bool(args.dry_run),
        "n_universe": 0,
        "n_scanned": 0,
        "n_errors": 0,
        "n_candidates": 0,
        "n_signals": 0,
        "n_notified": 0,
        "duration": 0.0,
        "errors": [],
    }

    # 1. Universe ---------------------------------------------------------
    tickers = _split_list(args.tickers)
    indices = _split_list(args.indices) or None
    if tickers:
        instruments = instruments_from_tickers(tickers, region)
    else:
        try:
            instruments = universe.load_universe(
                cfg, region=None if region == "all" else region, indices=indices
            )
        except Exception as exc:  # noqa: BLE001
            log.exception("Impossible de charger l'univers : %s", exc)
            instruments = []
    run_info["n_universe"] = len(instruments)
    if not instruments:
        log.error("Univers vide : rien à scanner (région=%s, indices=%s).", region, indices)
        run_info["duration"] = round(time.time() - t0, 1)
        return EXIT_FATAL, run_info
    log.info("Univers : %d instruments (région=%s, unité=%s)", len(instruments), region, tf)

    # 2. Data -------------------------------------------------------------
    all_tickers = [i.ticker for i in instruments]
    try:
        frames = data.fetch_ohlcv(all_tickers, tf, cfg) or {}
    except Exception as exc:  # noqa: BLE001
        log.exception("Échec du téléchargement des cours : %s", exc)
        frames = {}
    log.info("Cours reçus pour %d / %d instruments", len(frames), len(all_tickers))
    if not frames:
        log.error("Aucune donnée de cours reçue (Yahoo indisponible ou bloqué ?).")
        run_info["n_errors"] = len(all_tickers)
        run_info["duration"] = round(time.time() - t0, 1)
        return EXIT_FATAL, run_info

    market_frames: dict[str, Any] = {}
    for r in sorted({i.region for i in instruments}):
        idx_ticker = (cfg.get("market_index") or {}).get(r)
        if not idx_ticker:
            continue
        try:
            market_frames[r] = data.fetch_index(idx_ticker, tf, cfg)
        except Exception as exc:  # noqa: BLE001
            log.warning("Indice de marché %s indisponible : %s", idx_ticker, exc)
            market_frames[r] = None

    # 3. Technical evaluation (no events / weekly yet) ---------------------
    by_ticker = {i.ticker: i for i in instruments}
    first_pass: dict[str, Signal] = {}
    for inst in instruments:
        df = frames.get(inst.ticker)
        if df is None or len(df) == 0:
            run_info["n_errors"] += 1
            continue
        run_info["n_scanned"] += 1
        try:
            sig = _evaluate_one(signals, inst, df, tf, cfg, market_df=market_frames.get(inst.region))
        except Exception as exc:  # noqa: BLE001
            run_info["n_errors"] += 1
            run_info["errors"].append(f"{inst.ticker}: {exc}")
            log.warning("Erreur d'analyse %s : %s", inst.ticker, exc, exc_info=log.isEnabledFor(logging.DEBUG))
            continue
        if sig is not None and sig.passed:
            first_pass[inst.ticker] = sig
    run_info["n_candidates"] = len(first_pass)
    log.info("Pré-filtre technique : %d candidats", len(first_pass))

    # 4. Enrich candidates: weekly trend (daily scans) + events -------------
    weekly_frames: dict[str, Any] = {}
    if tf == "1d" and first_pass:
        try:
            weekly_frames = data.fetch_ohlcv(list(first_pass), "1wk", cfg) or {}
        except Exception as exc:  # noqa: BLE001
            log.warning("Données hebdomadaires indisponibles : %s", exc)

    horizon = 120 if tf == "1d" else 240
    final: list[Signal] = []
    for ticker, sig0 in first_pass.items():
        inst = by_ticker[ticker]
        try:
            evs = events_mod.get_events(ticker, horizon_days=horizon) or []
        except Exception as exc:  # noqa: BLE001
            log.debug("Événements indisponibles pour %s : %s", ticker, exc)
            evs = []
        try:
            sig = _evaluate_one(signals, inst, frames[ticker], tf, cfg, events=evs,
                                weekly_df=weekly_frames.get(ticker),
                                market_df=market_frames.get(inst.region))
        except Exception as exc:  # noqa: BLE001
            log.warning("Erreur de ré-analyse %s : %s (résultat technique conservé)", ticker, exc)
            sig = sig0
            sig.events = evs
        if sig is not None and sig.passed:
            final.append(sig)

    final.sort(key=lambda s: s.score, reverse=True)
    run_info["n_signals"] = len(final)
    log.info("Signaux retenus : %d", len(final))

    # 5. Charts + notifications + state ------------------------------------
    state_path = (cfg.get("paths") or {}).get("state_file", "state/signals.json")
    try:
        st = state_mod.load_state(state_path)
    except Exception as exc:  # noqa: BLE001
        log.warning("État illisible (%s), on repart d'un état vide.", exc)
        st = {}

    tg_cfg = cfg.get("telegram") or {}
    tg_enabled = bool(tg_cfg.get("enabled", True))
    send_chart = bool(tg_cfg.get("send_chart", True))
    max_signals = int(tg_cfg.get("max_signals_per_run", 15) or 15)

    notified: list[Signal] = []
    for sig in final:
        try:
            path = chart_path_for(cfg, sig)
            os.makedirs(os.path.dirname(path) or ".", exist_ok=True)
            df = frames[sig.instrument.ticker]
            try:
                from scanner import indicators
                df = indicators.add_indicators(df.copy(), cfg, tf)
            except Exception:  # noqa: BLE001 - chart computes missing indicators itself
                pass
            sig.chart_path = chart.render_chart(sig, df, path)
        except Exception as exc:  # noqa: BLE001
            log.warning("Graphique impossible pour %s : %s", sig.instrument.ticker, exc)
            sig.chart_path = None

        try:
            if not state_mod.should_notify(st, sig, cfg, today):
                log.info("%s : déjà signalé récemment (délai de carence), pas de notification.", sig.key)
                continue
        except Exception as exc:  # noqa: BLE001
            log.warning("should_notify a échoué pour %s : %s", sig.key, exc)

        if len(notified) >= max_signals:
            log.info("Limite de %d notifications atteinte, %s non envoyé.", max_signals, sig.key)
            continue

        try:
            text = notify.format_message(sig)
        except Exception as exc:  # noqa: BLE001
            log.warning("Mise en forme du message impossible pour %s : %s", sig.key, exc)
            continue

        image = sig.chart_path if (send_chart and sig.chart_path) else None
        if args.dry_run:
            print("=" * 70)
            print(text)
            if image:
                print(f"[graphique : {image}]")
            ok = True
        elif tg_enabled:
            try:
                ok = notify.send_telegram(text, image_path=image, cfg=cfg)
            except Exception as exc:  # noqa: BLE001
                log.warning("Envoi Telegram échoué pour %s : %s", sig.key, exc)
                ok = False
        else:
            ok = True  # Telegram disabled: still record so the report/cooldown work.

        if ok:
            notified.append(sig)
            if not args.dry_run:
                try:
                    state_mod.record(st, sig, today)
                except Exception as exc:  # noqa: BLE001
                    log.warning("Enregistrement de l'état échoué pour %s : %s", sig.key, exc)
    run_info["n_notified"] = len(notified)

    # 6. Save state, report, summary ----------------------------------------
    if not args.dry_run:
        try:
            os.makedirs(os.path.dirname(state_path) or ".", exist_ok=True)
            state_mod.save_state(st, state_path)
        except Exception as exc:  # noqa: BLE001
            log.error("Sauvegarde de l'état impossible : %s", exc)

    run_info["duration"] = round(time.time() - t0, 1)

    report_enabled = bool((cfg.get("report") or {}).get("enabled", True))
    if report_enabled and not args.no_report:
        try:
            out = report.write_report(final, st, cfg, run_info)
            log.info("Rapport écrit : %s", out)
        except Exception as exc:  # noqa: BLE001
            log.error("Rapport HTML impossible : %s", exc)

    if args.dry_run:
        print("=" * 70)
        print(f"[dry-run] {len(final)} signal(aux), {run_info['n_scanned']} analysés, "
              f"{run_info['n_errors']} erreurs, {run_info['duration']} s")
    elif tg_enabled:
        try:
            notify.send_summary(notified, run_info, cfg)
        except Exception as exc:  # noqa: BLE001
            log.warning("Résumé Telegram impossible : %s", exc)

    log.info(
        "Terminé : %d analysés, %d erreurs, %d signaux, %d notifiés en %.1f s",
        run_info["n_scanned"], run_info["n_errors"], run_info["n_signals"],
        run_info["n_notified"], run_info["duration"],
    )
    return EXIT_OK, run_info


def main(argv: Optional[list[str]] = None) -> int:
    args = parse_args(argv)
    setup_logging(args.verbose)
    try:
        cfg = load_config(args.config)
    except ConfigError as exc:
        log.error("%s", exc)
        return EXIT_CONFIG
    # Relative paths in config.yaml are relative to the repository root.
    try:
        os.chdir(cfg["_root"])
    except OSError as exc:
        log.error("Impossible d'aller dans le dossier du projet %s : %s", cfg.get("_root"), exc)
        return EXIT_FATAL
    try:
        code, _ = run(args, cfg)
    except KeyboardInterrupt:
        log.error("Interrompu.")
        return 130
    except Exception as exc:  # noqa: BLE001
        log.exception("Erreur fatale : %s", exc)
        return EXIT_FATAL
    return code


if __name__ == "__main__":
    sys.exit(main())
