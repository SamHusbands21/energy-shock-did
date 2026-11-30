"""
Expanding-window path of the headline estimate.

For each end date d after the event, the level-shift regression is re-run on
[PRE_START, d] using only observations dated on or before d. The last point
is the headline estimate. Because the pre-window is fixed, earlier points
never change when later data arrive (apart from revisions to past prints,
since the path is computed on the current data vintage).
"""

from __future__ import annotations

import pandas as pd

from src import config
from src.estimate import deseasonalize, fit_level_shift, window
from src.spreads import Spread

MIN_POST_DAILY = 5
MIN_POST_WEEKLY = 2


def _end_dates(w: pd.Series, frequency: str) -> list[pd.Timestamp]:
    post = w.index[w.index >= config.EVENT]
    min_post = MIN_POST_WEEKLY if frequency == "weekly" else MIN_POST_DAILY
    return list(post[min_post - 1:])


def estimate_path(sp: Spread) -> list[dict]:
    w = window(sp.series)
    wd = window(deseasonalize(sp.series))
    rows = []
    for d in _end_dates(w, sp.frequency):
        lvl = fit_level_shift(w[w.index <= d])
        ds = fit_level_shift(wd[wd.index <= d])
        rows.append(
            {
                "date": d.strftime("%Y-%m-%d"),
                "difference": round(lvl["difference"], 4),
                "ci95_low": round(lvl["ci95_low"], 4),
                "ci95_high": round(lvl["ci95_high"], 4),
                "deseason_difference": round(ds["difference"], 4),
                "n_post": lvl["n_post"],
            }
        )
    return rows


def estimate_path_all(spreads: list[Spread]) -> dict[str, list[dict]]:
    return {sp.name: estimate_path(sp) for sp in spreads if sp.name != config.CONSTANT_FX_NAME}
