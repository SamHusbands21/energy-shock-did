"""
Daily closes from Yahoo Finance's public chart endpoint.

Uses requests + certifi with a browser User-Agent and tries both query hosts.
Returns an empty Series on failure so the caller decides whether that is fatal.
"""

from __future__ import annotations

import time
from datetime import datetime, timezone

import pandas as pd
import requests

_UA = (
    "Mozilla/5.0 (Windows NT 10.0; Win64; x64) "
    "AppleWebKit/537.36 (KHTML, like Gecko) "
    "Chrome/122.0.0.0 Safari/537.36"
)
_SESSION: requests.Session | None = None


def _session() -> requests.Session:
    global _SESSION
    if _SESSION is None:
        s = requests.Session()
        s.headers.update({"User-Agent": _UA, "Accept": "application/json"})
        try:
            import certifi

            s.verify = certifi.where()
        except ImportError:
            pass
        try:
            s.get("https://fc.yahoo.com", timeout=10, allow_redirects=True)
        except requests.RequestException:
            pass
        _SESSION = s
    return _SESSION


def _parse_chart(payload: dict) -> pd.Series:
    result = ((payload or {}).get("chart") or {}).get("result")
    if not result:
        return pd.Series(dtype=float)
    block = result[0]
    stamps = block.get("timestamp") or []
    closes = (((block.get("indicators") or {}).get("quote") or [{}])[0]).get("close") or []
    rows = {}
    for i, t in enumerate(stamps):
        if t is None or i >= len(closes) or closes[i] is None:
            continue
        day = datetime.fromtimestamp(int(t), tz=timezone.utc).replace(tzinfo=None)
        rows[pd.Timestamp(day).normalize()] = float(closes[i])
    s = pd.Series(rows, dtype=float).sort_index()
    return s[~s.index.duplicated(keep="last")]


def close_series(ticker: str, start: str, end: str) -> pd.Series:
    """Daily close for one ticker between start and end (inclusive)."""
    params = {
        "interval": "1d",
        "period1": str(int(pd.Timestamp(start, tz="UTC").timestamp())),
        # Yahoo's end is exclusive.
        "period2": str(int((pd.Timestamp(end, tz="UTC") + pd.Timedelta(days=1)).timestamp())),
    }
    sess = _session()
    last_exc: Exception | None = None
    for host in ("query1.finance.yahoo.com", "query2.finance.yahoo.com"):
        url = f"https://{host}/v8/finance/chart/{ticker}"
        for _attempt in range(3):
            try:
                resp = sess.get(url, params=params, timeout=30)
                if resp.status_code == 429:
                    time.sleep(3.0)
                    continue
                if resp.status_code == 404:
                    return pd.Series(dtype=float, name=ticker)
                resp.raise_for_status()
                s = _parse_chart(resp.json())
                s.name = ticker
                return s
            except (requests.RequestException, ValueError) as exc:
                last_exc = exc
                time.sleep(1.0)
    if last_exc is not None:
        print(f"  Yahoo {ticker}: {type(last_exc).__name__}: {last_exc}")
    return pd.Series(dtype=float, name=ticker)
