"""
Estimators.

For each spread s_t the headline is the coefficient on a post dummy in

    s_t = a + b * 1[t >= event] + e_t,

estimated on the window [PRE_START, last observation], which equals the
post-window mean minus the pre-window mean. Because s_t is itself the
difference between an exposed price and a benchmark price, b is a
difference in differences: the change in the exposed leg net of the change
in the benchmark leg. Standard errors are Newey–West (Bartlett kernel).
"""

from __future__ import annotations

import numpy as np
import pandas as pd
import statsmodels.api as sm

from src import config
from src.spreads import Spread


def nw_lags(n: int) -> int:
    """Newey–West rule of thumb floor(4 (T/100)^(2/9)), kept inside the sample."""
    if n < 3:
        return 1
    raw = int(np.floor(4.0 * (n / 100.0) ** (2.0 / 9.0)))
    return int(min(max(raw, 1), n - 2))


def window(s: pd.Series) -> pd.Series:
    return s[s.index >= config.PRE_START].dropna().sort_index()


def _hac_fit(y: pd.Series, X: pd.DataFrame):
    lags = nw_lags(len(y))
    res = sm.OLS(y.to_numpy(), X).fit(cov_type="HAC", cov_kwds={"maxlags": lags})
    return res, lags


def fit_level_shift(y: pd.Series) -> dict:
    """Post-minus-pre mean of y with a Newey–West 95% interval."""
    y = y.dropna().sort_index()
    post = pd.Series((y.index >= config.EVENT).astype(float), index=y.index, name="post")
    n_pre, n_post = int((post == 0).sum()), int((post == 1).sum())
    if n_pre < 2 or n_post < 2:
        raise RuntimeError(f"Need observations on both sides of {config.EVENT.date()} (pre={n_pre}, post={n_post}).")
    res, lags = _hac_fit(y, sm.add_constant(post))
    ci = res.conf_int(alpha=0.05)
    return {
        "n_pre": n_pre,
        "n_post": n_post,
        "sample_start": y.index.min().date().isoformat(),
        "sample_end": y.index.max().date().isoformat(),
        "pre_mean": float(y[post == 0].mean()),
        "post_mean": float(y[post == 1].mean()),
        "difference": float(res.params["post"]),
        "hac_se": float(res.bse["post"]),
        "ci95_low": float(ci.loc["post", 0]),
        "ci95_high": float(ci.loc["post", 1]),
        "hac_lags": lags,
    }


def fit_pre_trend(y: pd.Series) -> dict:
    """Slope of y on calendar time inside the pre-window, scaled to 30 days."""
    pre = y[(y.index >= config.PRE_START) & (y.index < config.EVENT)].dropna().sort_index()
    if len(pre) < 3:
        raise RuntimeError("Pre-window has too few observations for a trend.")
    t = pd.Series((pre.index - pre.index[0]).days.astype(float), index=pre.index, name="t")
    res, _ = _hac_fit(pre, sm.add_constant(t))
    ci = res.conf_int(alpha=0.05)
    return {
        "pre_trend_per_30d": float(res.params["t"]) * 30.0,
        "pre_trend_se": float(res.bse["t"]) * 30.0,
        "pre_trend_ci95_low": float(ci.loc["t", 0]) * 30.0,
        "pre_trend_ci95_high": float(ci.loc["t", 1]) * 30.0,
    }


def deseasonalize(full: pd.Series) -> pd.Series:
    """Subtract the 2023–2024 mean of the same ISO week."""
    hist = full[(full.index >= config.SEASON_START) & (full.index <= config.SEASON_END)].dropna()
    if hist.empty:
        raise RuntimeError("No 2023–2024 history to build the ISO-week normal.")
    normal = hist.groupby(hist.index.isocalendar().week.to_numpy().astype(int)).mean()
    week = pd.Series(full.index.isocalendar().week.to_numpy().astype(int), index=full.index)
    return (full - week.map(normal)).dropna()


def phase_labels(index: pd.DatetimeIndex) -> pd.Series:
    """'pre' or the name of the post-window phase each date falls in."""
    labels = pd.Series("pre", index=index, dtype=object)
    for name, start in config.PHASES:
        labels[index >= start] = name
    return labels


def fit_phases(y: pd.Series) -> list[dict]:
    """One dummy per post-window phase, pre-window as the omitted baseline."""
    y = y.dropna().sort_index()
    labels = phase_labels(y.index)
    present = [name for name, _ in config.PHASES if (labels == name).sum() >= 2]
    if not present:
        return []
    X = pd.DataFrame({name: (labels == name).astype(float) for name in present}, index=y.index)
    keep = (labels == "pre") | labels.isin(present)
    y, X = y[keep], X[keep]
    res, _ = _hac_fit(y, sm.add_constant(X))
    ci = res.conf_int(alpha=0.05)
    return [
        {
            "phase": name,
            "est": float(res.params[name]),
            "lo": float(ci.loc[name, 0]),
            "hi": float(ci.loc[name, 1]),
            "n": int((labels == name).sum()),
        }
        for name in present
    ]


def estimate_spread(sp: Spread) -> dict:
    w = window(sp.series)
    level = fit_level_shift(w)
    gap = level["post_mean"] - level["pre_mean"]
    if abs(level["difference"] - gap) > 1e-8:
        raise RuntimeError(f"{sp.name}: OLS difference {level['difference']} != mean gap {gap}")
    deseas = fit_level_shift(window(deseasonalize(sp.series)))
    return {
        "pair": sp.name,
        "key": sp.key,
        "unit": sp.unit,
        "frequency": sp.frequency,
        **level,
        **fit_pre_trend(w),
        "deseason_difference": deseas["difference"],
        "deseason_hac_se": deseas["hac_se"],
        "deseason_ci95_low": deseas["ci95_low"],
        "deseason_ci95_high": deseas["ci95_high"],
        "constant_fx_difference": np.nan,
    }


def estimate_all(spreads: list[Spread]) -> pd.DataFrame:
    frame = pd.DataFrame([estimate_spread(sp) for sp in spreads])
    const = frame.loc[frame["pair"] == config.CONSTANT_FX_NAME, "difference"]
    if not const.empty:
        frame.loc[frame["pair"] == "TTF − Henry Hub", "constant_fx_difference"] = float(const.iloc[0])
    return frame


def phases_all(spreads: list[Spread]) -> list[dict]:
    rows = []
    for sp in spreads:
        if sp.name == config.CONSTANT_FX_NAME:
            continue
        for rec in fit_phases(window(sp.series)):
            rows.append({"pair": sp.name, **rec})
    return rows
