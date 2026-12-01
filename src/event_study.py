"""
Weekly event study.

On the window [PRE_START, last observation], each spread observation is
regressed on a constant and one dummy per post-event week:

    s_t = a + sum_k g_k * 1[t in week k] + e_t,   k = post-event weeks.

The pre-window is the omitted baseline, so g_k is the mean of the spread in
week k minus the pre-window mean. Weeks end on Friday; a week is post when
its Friday is on or after the event date, so the first post week (ending
6 March 2026) contains 28 February. Standard errors are Newey–West.

For the weekly jet series there is one observation per week, so its bands
carry only the uncertainty in the pre-window mean.
"""

from __future__ import annotations

import pandas as pd
import statsmodels.api as sm

from src import config
from src.estimate import deseasonalize, nw_lags, window
from src.spreads import Spread


def week_ending(index: pd.DatetimeIndex) -> pd.DatetimeIndex:
    """Friday that ends the Saturday–Friday week containing each date."""
    offset = (4 - index.day_of_week) % 7
    return (index + pd.to_timedelta(offset, unit="D")).normalize()


def event_study(y: pd.Series) -> list[dict]:
    y = y.dropna().sort_index()
    weeks = pd.Series(week_ending(y.index), index=y.index)
    post_weeks = sorted(w for w in weeks.unique() if w >= config.EVENT)
    if not post_weeks:
        return []
    cols = {w.strftime("%Y-%m-%d"): (weeks == w).astype(float) for w in post_weeks}
    X = sm.add_constant(pd.DataFrame(cols, index=y.index))
    lags = nw_lags(len(y))
    res = sm.OLS(y.to_numpy(), X).fit(cov_type="HAC", cov_kwds={"maxlags": lags})
    ci = res.conf_int(alpha=0.05)
    return [
        {
            "week": col,
            "est": float(res.params[col]),
            "lo": float(ci.loc[col, 0]),
            "hi": float(ci.loc[col, 1]),
            "n": int(X[col].sum()),
        }
        for col in cols
    ]


def event_study_all(spreads: list[Spread]) -> tuple[dict[str, list[dict]], dict[str, list[dict]]]:
    raw, deseas = {}, {}
    for sp in spreads:
        if sp.name == config.CONSTANT_FX_NAME:
            continue
        raw[sp.name] = event_study(window(sp.series))
        deseas[sp.name] = event_study(window(deseasonalize(sp.series)))
    return raw, deseas


def weekly_means(s: pd.Series) -> list[dict]:
    w = window(s)
    grouped = w.groupby(week_ending(w.index)).mean()
    return [{"week": d.strftime("%Y-%m-%d"), "value": float(v)} for d, v in grouped.items()]
