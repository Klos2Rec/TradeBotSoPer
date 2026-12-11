"""Scan universe: index constituents scraped from Wikipedia, cached on disk.

Public API
----------
* ``load_universe(cfg, region=None, indices=None) -> list[Instrument]``
* ``get_index_constituents(index_key, cfg, session=None, force=False) -> list[Instrument]``

Pure, network-free helpers (unit tested with HTML / DataFrame fixtures):
``clean_symbol``, ``to_yahoo_ticker``, ``find_ticker_column``, ``find_name_column``,
``constituents_from_tables``, ``constituents_from_text``, ``parse_constituents``.

Cache: ``<paths.universe_dir>/<index>.csv`` with columns
``ticker,name,index,region,currency``; reused while younger than
``universe_cache_days``; used even when stale if the scrape fails.
"""
from __future__ import annotations

import html as html_lib
import io
import logging
import re
import time
import unicodedata
from pathlib import Path
from typing import Any, Iterable, Optional

import pandas as pd
import requests

from .models import Instrument

log = logging.getLogger(__name__)

REPO_ROOT = Path(__file__).resolve().parents[1]

USER_AGENT = (
    "Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36 (KHTML, like Gecko) "
    "Chrome/124.0 Safari/537.36 StockScanner/1.0 (free stock scanner; GitHub Actions)"
)

CACHE_COLUMNS = ["ticker", "name", "index", "region", "currency"]

# Default currency per index key (Yahoo convention: London prices are in pence -> "GBp").
INDEX_CURRENCY = {
    "cac40": "EUR", "sbf120": "EUR", "dax40": "EUR", "eurostoxx50": "EUR", "aex": "EUR",
    "ftse100": "GBp",
    "sp500": "USD", "nasdaq100": "USD",
    "nikkei225": "JPY", "hangseng": "HKD",
}
SUFFIX_CURRENCY = {
    ".PA": "EUR", ".AS": "EUR", ".BR": "EUR", ".MI": "EUR", ".LS": "EUR", ".IR": "EUR",
    ".DE": "EUR", ".F": "EUR", ".MC": "EUR", ".HE": "EUR", ".VI": "EUR",
    ".L": "GBp", ".SW": "CHF", ".CO": "DKK", ".ST": "SEK", ".OL": "NOK",
    ".T": "JPY", ".HK": "HKD",
}
REGION_CURRENCY = {"europe": "EUR", "usa": "USD", "asia": "", "crypto": "USD"}

# Yahoo suffixes we recognise as "ticker already carries its exchange".
KNOWN_SUFFIXES = tuple(sorted(SUFFIX_CURRENCY.keys(), key=len, reverse=True))

# Exchange text (normalised, lowercase, no accents) -> Yahoo suffix. Order matters.
EXCHANGE_SUFFIX: list[tuple[str, str]] = [
    ("paris", ".PA"),
    ("amsterdam", ".AS"),
    ("brussels", ".BR"), ("bruxelles", ".BR"),
    ("milan", ".MI"), ("borsa italiana", ".MI"), ("italian", ".MI"),
    ("lisbon", ".LS"), ("lisbonne", ".LS"),
    ("dublin", ".IR"),
    ("xetra", ".DE"), ("frankfurt", ".DE"), ("deutsche borse", ".DE"), ("fwb", ".DE"),
    ("madrid", ".MC"), ("bolsa", ".MC"), ("bme", ".MC"),
    ("helsinki", ".HE"),
    ("copenhagen", ".CO"),
    ("stockholm", ".ST"),
    ("vienna", ".VI"), ("wiener", ".VI"),
    ("oslo", ".OL"),
    ("london", ".L"),
    ("six swiss", ".SW"), ("zurich", ".SW"),
]
# Country (normalised) -> Yahoo suffix of the main exchange. Fallback only.
COUNTRY_SUFFIX: list[tuple[str, str]] = [
    ("france", ".PA"), ("germany", ".DE"), ("allemagne", ".DE"),
    ("netherlands", ".AS"), ("pays-bas", ".AS"),
    ("spain", ".MC"), ("espagne", ".MC"),
    ("italy", ".MI"), ("italie", ".MI"),
    ("belgium", ".BR"), ("belgique", ".BR"),
    ("finland", ".HE"), ("finlande", ".HE"),
    ("ireland", ".IR"), ("irlande", ".IR"),
    ("portugal", ".LS"),
    ("austria", ".VI"), ("autriche", ".VI"),
]

# Column-name keywords (normalised). Priority order matters.
TICKER_KEYS = ["ticker", "symbol", "mnemonique", "mnemo", "epic", "sehk", "code"]
TICKER_EXCLUDE = ["isin", "sector", "secteur", "industry", "weight", "poids", "date",
                  "added", "removed", "former", "ajout", "retir", "postal", "naf"]
NAME_KEYS = ["company", "security", "societe", "entreprise", "constituent", "issuer",
             "name", "nom", "firm"]
NAME_EXCLUDE = ["ticker", "symbol", "code", "isin", "date", "added", "removed", "former"]
EXCHANGE_KEYS = ["main listing", "listing", "stock exchange", "exchange", "place de cotation",
                 "marche", "bourse"]
COUNTRY_KEYS = ["country", "pays", "registered office", "headquarters", "siege", "domicile"]

_VALID_TICKER = re.compile(r"^[A-Z0-9][A-Z0-9\-\.]*$")


# --------------------------------------------------------------- helpers ----
def _norm(text: Any) -> str:
    """Lowercase, strip footnotes/accents/extra spaces (for column-name matching)."""
    s = str(text)
    s = re.sub(r"\[.*?\]", "", s)
    s = unicodedata.normalize("NFKD", s).encode("ascii", "ignore").decode("ascii")
    return re.sub(r"\s+", " ", s).strip().lower()


def _clean_text(value: Any) -> str:
    """Human text cell -> clean string ('' for NaN)."""
    if value is None:
        return ""
    if isinstance(value, float) and value != value:
        return ""
    s = str(value)
    s = re.sub(r"\[.*?\]", "", s)
    s = s.replace("\xa0", " ")
    s = re.sub(r"\s+", " ", s).strip()
    return "" if s.lower() in ("nan", "none") else s


def _resolve_path(p: str | Path) -> Path:
    path = Path(p)
    return path if path.is_absolute() else REPO_ROOT / path


def _flatten_columns(df: pd.DataFrame) -> pd.DataFrame:
    """Flatten MultiIndex headers ('Added','Ticker') -> 'Added Ticker' and make names unique."""
    df = df.copy()
    if isinstance(df.columns, pd.MultiIndex):
        cols: list[str] = []
        for tup in df.columns:
            parts: list[str] = []
            for p in tup:
                p = str(p).strip()
                if not p or p.startswith("Unnamed") or p in parts:
                    continue
                parts.append(p)
            cols.append(" ".join(parts))
    else:
        cols = [str(c).strip() for c in df.columns]
    seen: dict[str, int] = {}
    unique: list[str] = []
    for c in cols:
        if c in seen:
            seen[c] += 1
            unique.append(f"{c}.{seen[c]}")
        else:
            seen[c] = 0
            unique.append(c)
    df.columns = unique
    return df


def _match_suffix(text: Any, table: list[tuple[str, str]]) -> Optional[str]:
    t = _norm(text) if text is not None else ""
    if not t or t == "nan":
        return None
    for key, suf in table:
        if key in t:
            return suf
    return None


def exchange_suffix(exchange: Any) -> Optional[str]:
    """'Euronext Paris' -> '.PA', 'Xetra' -> '.DE'; None if unknown."""
    return _match_suffix(exchange, EXCHANGE_SUFFIX)


def country_suffix(country: Any) -> Optional[str]:
    """'Germany' / 'Paris, France' -> main exchange suffix; None if unknown."""
    return _match_suffix(country, COUNTRY_SUFFIX)


# ------------------------------------------------------- ticker mapping ----
def clean_symbol(raw: Any) -> str:
    """Raw table cell -> bare upper-case symbol ('NYSE: BRK.B[1]' -> 'BRK.B', 'BP.' -> 'BP')."""
    if raw is None:
        return ""
    if isinstance(raw, float):
        if raw != raw:
            return ""
        if raw.is_integer():
            raw = int(raw)
    s = str(raw)
    s = re.sub(r"\[.*?\]", "", s)
    s = s.replace("\xa0", " ").strip()
    if ":" in s:
        s = s.split(":")[-1].strip()
    tokens = s.split()
    s = tokens[0] if tokens else ""
    s = s.strip().strip(".,;").upper()
    if s in ("NAN", "NONE", "-", "N/A"):
        return ""
    return s


def to_yahoo_ticker(raw: Any, index_key: str, suffix: str = "", region: str = "",
                    exchange: Any = None, country: Any = None) -> Optional[str]:
    """Map a Wikipedia symbol to a Yahoo Finance ticker. Returns None if unmappable.

    * Hang Seng: digits zero-padded to 4 + '.HK'   ('5' -> '0005.HK')
    * Nikkei: 4-char code + '.T'                   ('7203' -> '7203.T')
    * Already suffixed tickers are kept            ('AI.PA' -> 'AI.PA')
    * Class shares: '.' -> '-'                     ('BRK.B' -> 'BRK-B', 'BT.A' -> 'BT-A.L')
    * No configured suffix in Europe (Euro Stoxx 50): suffix from exchange, then country.
    """
    s = clean_symbol(raw)
    if not s:
        return None
    suffix = (suffix or "").strip()
    suf_up = suffix.upper()

    if suf_up == ".HK" or index_key == "hangseng":
        m = re.search(r"\d{1,5}", s)
        if not m:
            return None
        return f"{int(m.group()):04d}.HK"

    if suf_up == ".T" or index_key == "nikkei225":
        m = re.match(r"^([0-9][0-9A-Z]{3})(?![0-9A-Z])", s)
        if not m:
            return None
        return f"{m.group(1)}.T"

    for known in KNOWN_SUFFIXES:
        if s.endswith(known) and len(s) > len(known):
            base = s[: -len(known)].replace(".", "-")
            ticker = base + known
            return ticker if _VALID_TICKER.match(ticker) else None

    base = s.replace(".", "-")
    if suffix:
        ticker = base + suf_up if suf_up in KNOWN_SUFFIXES else base + suffix
    elif region and region != "usa":
        found = exchange_suffix(exchange) or country_suffix(country)
        if not found:
            return None
        ticker = base + found
    else:
        ticker = base
    return ticker if _VALID_TICKER.match(ticker) else None


# ------------------------------------------------------- table selection ----
def _find_column(columns: Iterable[Any], keys: list[str], exclude: list[str],
                 skip: Iterable[Any] = ()) -> Optional[Any]:
    skip = set(skip)
    normed = [(c, _norm(c)) for c in columns if c not in skip]
    for key in keys:
        for c, n in normed:
            if key in n and not any(b in n for b in exclude):
                return c
    return None


def find_ticker_column(columns: Iterable[Any]) -> Optional[Any]:
    """Return the column holding the symbol (Ticker/Symbol/Code/Mnémonique/EPIC...)."""
    return _find_column(columns, TICKER_KEYS, TICKER_EXCLUDE)


def find_name_column(columns: Iterable[Any], skip: Iterable[Any] = ()) -> Optional[Any]:
    return _find_column(columns, NAME_KEYS, NAME_EXCLUDE, skip)


def find_exchange_column(columns: Iterable[Any], skip: Iterable[Any] = ()) -> Optional[Any]:
    return _find_column(columns, EXCHANGE_KEYS, ["ticker", "symbol", "date"], skip)


def find_country_column(columns: Iterable[Any], skip: Iterable[Any] = ()) -> Optional[Any]:
    return _find_column(columns, COUNTRY_KEYS, ["ticker", "symbol", "date"], skip)


def _rows_from_table(df: pd.DataFrame, index_key: str, suffix: str, region: str) -> tuple[list[dict], bool]:
    """Extract (ticker, name) rows from one table. Returns (rows, has_name_column)."""
    df = _flatten_columns(df)
    tcol = find_ticker_column(df.columns)
    if tcol is None:
        return [], False
    ncol = find_name_column(df.columns, skip=[tcol])
    ecol = ccol = None
    if not suffix and region and region != "usa":
        ecol = find_exchange_column(df.columns, skip=[tcol, ncol])
        ccol = find_country_column(df.columns, skip=[tcol, ncol, ecol])
    rows: list[dict] = []
    for _, r in df.iterrows():
        ticker = to_yahoo_ticker(
            r[tcol], index_key, suffix, region,
            exchange=r[ecol] if ecol is not None else None,
            country=r[ccol] if ccol is not None else None,
        )
        if not ticker:
            continue
        name = _clean_text(r[ncol]) if ncol is not None else ""
        rows.append({"ticker": ticker, "name": name or ticker})
    return rows, ncol is not None


def constituents_from_tables(tables: list[pd.DataFrame], index_key: str, suffix: str = "",
                             region: str = "", min_rows: int = 5) -> pd.DataFrame:
    """Pick the constituents table (ticker column + name column, most valid rows)."""
    best: list[dict] = []
    best_score: tuple[int, int] = (-1, -1)
    for t in tables:
        if t is None or len(t) < min_rows:
            continue
        try:
            rows, has_name = _rows_from_table(t, index_key, suffix, region)
        except Exception as exc:  # malformed table: ignore it
            log.debug("table skipped (%s): %s", index_key, exc)
            continue
        if len(rows) < min_rows:
            continue
        score = (1 if has_name else 0, len(rows))
        if score > best_score:
            best, best_score = rows, score
    df = pd.DataFrame(best, columns=["ticker", "name"])
    return df.drop_duplicates("ticker", keep="first").reset_index(drop=True)


_TEXT_PATTERNS = {
    ".T": re.compile(r"(?:TYO|TSE|Tokyo Stock Exchange)\s*:\s*([0-9][0-9A-Z]{3})\b"),
    ".HK": re.compile(r"(?:SEHK|HKEX)\s*:\s*(\d{1,5})\b"),
}


def _html_to_text(fragment: str) -> str:
    text = re.sub(r"<[^>]+>", "", fragment)
    text = html_lib.unescape(text).replace("\xa0", " ")
    return re.sub(r"\s+", " ", text).strip()


def constituents_from_text(html: str, index_key: str, suffix: str) -> pd.DataFrame:
    """Fallback for pages listing constituents as text, e.g. 'Toyota Motor (TYO: 7203)'."""
    pat = _TEXT_PATTERNS.get((suffix or "").upper())
    rows: list[dict] = []
    if pat is None or not html:
        return pd.DataFrame(rows, columns=["ticker", "name"])
    items = re.findall(r"<li[^>]*>(.*?)</li>", html, flags=re.S | re.I)
    for item in items:
        text = _html_to_text(item)
        m = pat.search(text)
        if not m:
            continue
        ticker = to_yahoo_ticker(m.group(1), index_key, suffix)
        if not ticker:
            continue
        name = re.split(r"\s*\(", text)[0].strip(" -–,") or ticker
        rows.append({"ticker": ticker, "name": name})
    if not rows:  # no <li>: scan the whole text
        for m in pat.finditer(_html_to_text(html)):
            ticker = to_yahoo_ticker(m.group(1), index_key, suffix)
            if ticker:
                rows.append({"ticker": ticker, "name": ticker})
    df = pd.DataFrame(rows, columns=["ticker", "name"])
    return df.drop_duplicates("ticker", keep="first").reset_index(drop=True)


def read_html_tables(html: str) -> list[pd.DataFrame]:
    """pandas.read_html wrapper; [] when the page has no table."""
    try:
        return pd.read_html(io.StringIO(html), flavor="lxml")
    except ValueError:  # "No tables found"
        return []


def index_currency(index_key: str, icfg: dict, ticker: str = "") -> str:
    if icfg.get("currency"):
        return str(icfg["currency"])
    if index_key in INDEX_CURRENCY:
        return INDEX_CURRENCY[index_key]
    for suf in KNOWN_SUFFIXES:
        if ticker.upper().endswith(suf):
            return SUFFIX_CURRENCY[suf]
    return REGION_CURRENCY.get(str(icfg.get("region", "")), "")


def parse_constituents(html: str, index_key: str, icfg: dict, min_rows: int = 5) -> pd.DataFrame:
    """Wikipedia HTML -> DataFrame[ticker,name,index,region,currency] (may be empty)."""
    suffix = str(icfg.get("suffix", "") or "")
    region = str(icfg.get("region", "") or "")
    df = constituents_from_tables(read_html_tables(html), index_key, suffix, region, min_rows)
    if df.empty and suffix.upper() in _TEXT_PATTERNS:
        df = constituents_from_text(html, index_key, suffix)
    df = df.copy()
    df["index"] = index_key
    df["region"] = region
    df["currency"] = [index_currency(index_key, icfg, t) for t in df["ticker"]]
    return df[CACHE_COLUMNS].reset_index(drop=True)


# ------------------------------------------------------------ cache / IO ----
def cache_path(cfg: dict, index_key: str) -> Path:
    udir = (cfg.get("paths") or {}).get("universe_dir", "data/universe")
    return _resolve_path(udir) / f"{index_key}.csv"


def cache_is_fresh(path: Path, max_age_days: float, now: Optional[float] = None) -> bool:
    if not path.exists():
        return False
    now = time.time() if now is None else now
    return (now - path.stat().st_mtime) < float(max_age_days) * 86400.0


def read_cache(path: Path) -> Optional[pd.DataFrame]:
    try:
        df = pd.read_csv(path, dtype=str, keep_default_na=False)
    except Exception as exc:
        log.warning("cache illisible %s: %s", path, exc)
        return None
    if "ticker" not in df.columns or df.empty:
        return None
    for c in CACHE_COLUMNS:
        if c not in df.columns:
            df[c] = ""
    return df[CACHE_COLUMNS]


def write_cache(df: pd.DataFrame, path: Path) -> None:
    try:
        path.parent.mkdir(parents=True, exist_ok=True)
        df[CACHE_COLUMNS].to_csv(path, index=False, encoding="utf-8")
    except Exception as exc:
        log.warning("impossible d'écrire le cache %s: %s", path, exc)


def _make_session() -> requests.Session:
    s = requests.Session()
    s.headers.update({"User-Agent": USER_AGENT, "Accept-Language": "en,fr;q=0.8"})
    return s


def _fetch_html(url: str, session: Optional[requests.Session] = None, timeout: int = 30) -> str:
    sess = session or _make_session()
    resp = sess.get(url, timeout=timeout, headers={"User-Agent": USER_AGENT})
    resp.raise_for_status()
    return resp.text


def _df_to_instruments(df: pd.DataFrame, index_key: str, icfg: dict) -> list[Instrument]:
    out: list[Instrument] = []
    region = str(icfg.get("region", "") or "")
    for _, r in df.iterrows():
        ticker = str(r.get("ticker", "") or "").strip()
        if not ticker:
            continue
        out.append(Instrument(
            ticker=ticker,
            name=str(r.get("name", "") or ticker),
            index=str(r.get("index", "") or index_key),
            region=str(r.get("region", "") or region),  # type: ignore[arg-type]
            currency=str(r.get("currency", "") or index_currency(index_key, icfg, ticker)),
        ))
    return out


# ------------------------------------------------------------ public API ----
def get_index_constituents(index_key: str, cfg: dict, session: Optional[requests.Session] = None,
                           force: bool = False) -> list[Instrument]:
    """Constituents of one index: static list, or fresh cache, else scrape, else stale cache, else []."""
    icfg = (cfg.get("indices") or {}).get(index_key) or {}
    static_tickers = icfg.get("tickers")
    if isinstance(static_tickers, list) and static_tickers:
        region = str(icfg.get("region", "") or "")
        out: list[Instrument] = []
        for item in static_tickers:
            if isinstance(item, dict):
                ticker = str(item.get("ticker", "")).strip()
                name = str(item.get("name", "") or ticker)
                cur = str(item.get("currency", "") or "")
            else:
                ticker = str(item).strip()
                name, cur = ticker, ""
            if not ticker:
                continue
            if not cur:
                cur = index_currency(index_key, icfg, ticker)
            out.append(Instrument(ticker=ticker, name=name, index=index_key, region=region, currency=cur))  # type: ignore[arg-type]
        return out

    path = cache_path(cfg, index_key)
    max_age = float(cfg.get("universe_cache_days", 7))
    stale = read_cache(path) if path.exists() else None

    if not force and stale is not None and cache_is_fresh(path, max_age):
        return _df_to_instruments(stale, index_key, icfg)

    url = icfg.get("wiki")
    if url:
        try:
            html = _fetch_html(url, session)
            df = parse_constituents(html, index_key, icfg)
            if not df.empty:
                if stale is not None and len(df) < 0.5 * len(stale):
                    log.warning("%s: seulement %d titres extraits (cache: %d), cache conservé",
                                index_key, len(df), len(stale))
                else:
                    write_cache(df, path)
                    log.info("%s: %d titres extraits de %s", index_key, len(df), url)
                    return _df_to_instruments(df, index_key, icfg)
            else:
                log.warning("%s: aucune table de composition trouvée sur %s", index_key, url)
        except Exception as exc:
            log.warning("%s: échec du téléchargement de %s: %s", index_key, url, exc)

    if stale is not None:
        log.info("%s: utilisation du cache (périmé) %s", index_key, path)
        return _df_to_instruments(stale, index_key, icfg)
    return []


def _extra_instruments(cfg: dict, region: Optional[str]) -> list[Instrument]:
    out: list[Instrument] = []
    for reg, items in (cfg.get("extra_tickers") or {}).items():
        if region and reg != region:
            continue
        for item in items or []:
            if isinstance(item, dict):
                ticker = str(item.get("ticker", "")).strip()
                name = str(item.get("name", "") or ticker)
                cur = str(item.get("currency", "") or "")
            else:
                ticker = str(item).strip()
                name, cur = ticker, ""
            if not ticker:
                continue
            if not cur:
                cur = index_currency("extra", {"region": reg}, ticker)
                if reg == "usa" and "." not in ticker:
                    cur = "USD"
            out.append(Instrument(ticker=ticker, name=name, index="extra", region=reg, currency=cur))  # type: ignore[arg-type]
    return out


def load_universe(cfg: dict, region: str | None = None,
                  indices: list[str] | None = None) -> list[Instrument]:
    """All instruments to scan.

    * ``indices`` given: exactly those index keys (even if disabled), no extra tickers.
    * otherwise: every enabled index (+ ``extra_tickers``), optionally filtered by ``region``.
    Tickers are de-duplicated across indices (first occurrence kept).
    """
    all_idx = cfg.get("indices") or {}
    if indices:
        keys = [k for k in indices if k in all_idx]
        for k in indices:
            if k not in all_idx:
                log.warning("indice inconnu dans config.yaml: %s", k)
    else:
        keys = [k for k, v in all_idx.items() if (v or {}).get("enabled", True)]
    if region:
        keys = [k for k in keys if (all_idx[k] or {}).get("region") == region]

    session = _make_session()
    seen: set[str] = set()
    out: list[Instrument] = []
    for k in keys:
        for inst in get_index_constituents(k, cfg, session=session):
            if inst.ticker in seen:
                continue
            seen.add(inst.ticker)
            out.append(inst)
    if not indices:
        for inst in _extra_instruments(cfg, region):
            if inst.ticker not in seen:
                seen.add(inst.ticker)
                out.append(inst)
    log.info("univers: %d instruments (%s)", len(out), ", ".join(keys) or "aucun indice")
    return out
