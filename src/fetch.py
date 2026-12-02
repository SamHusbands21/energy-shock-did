"""
Price fetchers.

Sources
- FRED (keyless CSV) for the EIA spot series: Brent, WTI, Henry Hub, Gulf Coast jet.
- EIA API v2 for the same series when EIA_API_KEY is set (fresher by a day or so);
  FRED is the fallback.
- Yahoo Finance for front-month futures (TTF, JKM, HO, RB) and EUR/USD.

Each fetched series is written to .cache/<name>.csv so `--offline` runs can
reuse the last download.
"""

from __future__ import annotations

import io

import pandas as pd
import requests

from src import config
from src.yahoo import close_series

_EIA_BASE = "https://api.eia.gov/v2/seriesid"
_FRED_CSV = "https://fred.stlouisfed.org/graph/fredgraph.csv"

# key -> (description, EIA series id or None, FRED id or None, Yahoo ticker or None)
SERIES = {
    "brent": ("Brent spot, $/bbl", "PET.RBRTE.D", "DCOILBRENTEU", None),
    "wti": ("WTI Cushing spot, $/bbl", "PET.RWTC.D", "DCOILWTICO", None),
    "hh": ("Henry Hub spot, $/MMBtu", "NG.RNGWHHD.D", "DHHNGSP", None),
    "jet": ("US Gulf Coast jet fuel spot, $/gal (weekly)", "PET.EER_EPJK_PF4_RGC_DPG.W", "WJFUELUSGULF", None),
    "ttf_eur": ("ICE TTF front-month, EUR/MWh", None, None, "TTF=F"),
    "jkm": ("CME JKM front-month, $/MMBtu", None, None, "JKM=F"),
    "ulsd": ("NYMEX NY Harbor ULSD front-month, $/gal", None, None, "HO=F"),
    "gasoline": ("NYMEX RBOB front-month, $/gal", None, None, "RB=F"),
    "eur_usd": ("EUR/USD spot", None, None, "EURUSD=X"),
}


def clean(s: pd.Series) -> pd.Series:
    """Numeric, tz-naive, normalised daily index, one row per date, sorted."""
    out = pd.to_numeric(s, errors="coerce")
    out.index = pd.to_datetime(out.index)
    if getattr(out.index, "tz", None) is not None:
        out.index = out.index.tz_localize(None)
    out.index = out.index.normalize()
    out.index.name = None
    out = out[~out.index.duplicated(keep="last")].sort_index()
    return out.dropna()


def fred_series(series_id: str, start: str, end: str) -> pd.Series:
    resp = requests.get(_FRED_CSV, params={"id": series_id}, timeout=30)
    resp.raise_for_status()
    frame = pd.read_csv(io.StringIO(resp.text))
    s = pd.Series(
        pd.to_numeric(frame.iloc[:, 1], errors="coerce").to_numpy(),
        index=pd.to_datetime(frame.iloc[:, 0]),
        name=series_id,
    )
    return clean(s).loc[start:end]


def _eia_get(url: str, params: dict) -> requests.Response:
    """GET with a longer timeout and a retry on timeouts/connection errors."""
    last: Exception | None = None
    for attempt in range(1, config.EIA_ATTEMPTS + 1):
        try:
            resp = requests.get(url, params=params, timeout=config.EIA_TIMEOUT)
            resp.raise_for_status()
            return resp
        except (requests.Timeout, requests.ConnectionError) as exc:
            last = exc
            if attempt < config.EIA_ATTEMPTS:
                print(f"    EIA {type(exc).__name__}, retrying ({attempt}/{config.EIA_ATTEMPTS})")
    raise last


def eia_series(series_id: str, start: str, end: str) -> pd.Series:
    rows: list[dict] = []
    offset, length = 0, 5000
    while True:
        resp = _eia_get(
            f"{_EIA_BASE}/{series_id}",
            {
                "api_key": config.EIA_API_KEY,
                "start": start,
                "end": end,
                "offset": offset,
                "length": length,
            },
        )
        payload = resp.json().get("response", {})
        data = payload.get("data", [])
        if not data:
            break
        rows.extend(data)
        offset += length
        if offset >= int(payload.get("total", 0)):
            break
    if not rows:
        raise RuntimeError(f"EIA returned no data for {series_id}")
    frame = pd.DataFrame(rows)
    s = pd.Series(pd.to_numeric(frame["value"], errors="coerce").to_numpy(), index=pd.to_datetime(frame["period"]))
    # The seriesid endpoint does not always honour start/end.
    return clean(s).loc[start:end]


def _cache_path(key: str):
    return config.CACHE_DIR / f"{key}.csv"


def _write_cache(key: str, s: pd.Series) -> None:
    config.CACHE_DIR.mkdir(parents=True, exist_ok=True)
    s.rename("value").to_csv(_cache_path(key), index_label="date")


def _read_cache(key: str) -> pd.Series:
    path = _cache_path(key)
    if not path.exists():
        raise RuntimeError(f"--offline: no cached copy of {key} at {path}")
    frame = pd.read_csv(path, index_col=0, parse_dates=True)
    return clean(frame.iloc[:, 0])


def read_jet_history() -> pd.Series:
    """Stored EIA jet prints (empty Series if the file does not exist yet)."""
    path = config.JET_HISTORY
    if not path.exists():
        return pd.Series(dtype=float)
    frame = pd.read_csv(path, index_col=0, parse_dates=True)
    return clean(frame.iloc[:, 0])


def save_jet_history(jet: pd.Series) -> None:
    """Merge this run's jet series into the stored file. Never drops a print."""
    merged = clean(jet).combine_first(read_jet_history()).sort_index()
    config.JET_HISTORY.parent.mkdir(parents=True, exist_ok=True)
    merged.rename("jet_usd_gal").to_csv(config.JET_HISTORY, index_label="date", float_format="%.4f")


# Set after an EIA failure so the remaining spot series (which FRED mirrors in
# full) skip straight to FRED. Jet always tries EIA because it has no current
# keyless mirror.
_EIA_DOWN = False


def fetch_one(key: str, start: str, end: str) -> tuple[pd.Series, str]:
    """Return (series, source description) for one input series."""
    global _EIA_DOWN
    desc, eia_id, fred_id, ticker = SERIES[key]
    if ticker:
        s = clean(close_series(ticker, start, end))
        return s, f"Yahoo Finance {ticker}"

    eia: pd.Series | None = None
    if config.EIA_API_KEY and eia_id and (key == "jet" or not _EIA_DOWN):
        try:
            eia = eia_series(eia_id, start, end)
        except (requests.RequestException, RuntimeError) as exc:
            _EIA_DOWN = True
            print(f"  {key}: EIA failed ({type(exc).__name__}); falling back")
    elif _EIA_DOWN and key != "jet":
        print(f"  {key}: EIA unreachable earlier this run; using FRED")
    fred: pd.Series | None = None
    try:
        fred = fred_series(fred_id, start, end)
    except requests.RequestException as exc:
        if eia is None and key != "jet":
            raise
        print(f"  {key}: FRED failed ({type(exc).__name__})")

    if key == "jet":
        # Preference: live EIA (picks up revisions) → stored EIA prints → FRED.
        stored = read_jet_history().loc[start:end]
        parts = [p for p in (eia, stored, fred) if p is not None and not p.empty]
        if not parts:
            return pd.Series(dtype=float), "none"
        s = parts[0]
        for p in parts[1:]:
            s = s.combine_first(p)
        if eia is not None:
            src = f"EIA {eia_id} (stored history / FRED {fred_id} where EIA has no print)"
        elif not stored.empty:
            src = f"EIA {eia_id} from stored history to {stored.index.max().date()} (EIA API unreachable)"
        else:
            src = f"EIA {eia_id} via FRED {fred_id}"
        return s, src

    if eia is not None and fred is not None:
        return eia.combine_first(fred), f"EIA {eia_id} (FRED {fred_id} where EIA has no print)"
    if eia is not None:
        return eia, f"EIA {eia_id}"
    return fred, f"EIA {eia_id} via FRED {fred_id}"


def load_prices(end: str, offline: bool = False) -> tuple[dict[str, pd.Series], dict[str, str]]:
    print("Fetching prices…")
    prices: dict[str, pd.Series] = {}
    sources: dict[str, str] = {}
    for key in SERIES:
        if offline:
            s, src = _read_cache(key), f"cache ({SERIES[key][0]})"
            cached_src = config.CACHE_DIR / f"{key}.source.txt"
            if cached_src.exists():
                src = cached_src.read_text(encoding="utf-8").strip()
        else:
            s, src = fetch_one(key, config.FETCH_START, end)
            if not s.empty:
                _write_cache(key, s)
                (config.CACHE_DIR / f"{key}.source.txt").write_text(src, encoding="utf-8")
        if s.empty:
            raise RuntimeError(f"{key} ({SERIES[key][0]}) returned no observations.")
        print(f"  {key:9s} {s.index.min().date()} → {s.index.max().date()} ({len(s)} obs)  [{src}]")
        prices[key] = s
        sources[key] = src
    return prices, sources
