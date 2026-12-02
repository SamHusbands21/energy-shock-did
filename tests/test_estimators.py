from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from src import config, outputs
from src.estimate import deseasonalize, fit_level_shift, fit_phases, fit_pre_trend, nw_lags, window
from src.event_study import event_study, week_ending
from src.spreads import Spread, asof_fx, paired_spread


def _bdays(start: str, end: str) -> pd.DatetimeIndex:
    return pd.bdate_range(start, end)


def _noisy(idx: pd.DatetimeIndex, seed: int = 0) -> np.ndarray:
    return np.random.default_rng(seed).normal(0, 0.5, len(idx))


def test_level_shift_equals_mean_gap():
    idx = _bdays("2025-08-28", "2026-06-30")
    y = pd.Series(5.0 + _noisy(idx), index=idx)
    y[idx >= config.EVENT] += 3.0
    res = fit_level_shift(y)
    gap = y[idx >= config.EVENT].mean() - y[idx < config.EVENT].mean()
    assert res["difference"] == pytest.approx(gap, abs=1e-10)
    assert res["ci95_low"] < 3.0 < res["ci95_high"]
    assert res["n_pre"] + res["n_post"] == len(y)


def test_level_shift_needs_both_sides():
    idx = _bdays("2025-09-01", "2026-01-30")
    with pytest.raises(RuntimeError):
        fit_level_shift(pd.Series(1.0, index=idx))


def test_pre_trend_recovers_slope():
    idx = _bdays("2023-01-02", "2026-06-30")
    days = (idx - idx[0]).days.to_numpy()
    y = pd.Series(0.1 * days, index=idx)  # 0.1 per day = 3.0 per 30 days
    res = fit_pre_trend(y)
    assert res["pre_trend_per_30d"] == pytest.approx(3.0, abs=1e-8)


def test_deseasonalize_removes_pure_seasonal_pattern():
    idx = pd.date_range("2023-01-01", "2026-06-30", freq="D")
    week = idx.isocalendar().week.to_numpy().astype(float)
    y = pd.Series(np.sin(week / 52 * 2 * np.pi) * 4, index=idx)
    d = deseasonalize(y)
    assert d.abs().max() < 1e-9


def test_asof_fx_uses_last_rate_on_or_before():
    ttf = pd.Series([10.0, 20.0, 30.0], index=pd.to_datetime(["2026-01-05", "2026-01-06", "2026-01-08"]))
    fx = pd.Series([1.1, 1.2], index=pd.to_datetime(["2026-01-05", "2026-01-07"]))
    out = asof_fx(ttf, fx)
    assert list(out["eur_usd"]) == [1.1, 1.1, 1.2]


def test_paired_spread_inner_join():
    a = pd.Series([5.0, 6.0, 7.0], index=pd.to_datetime(["2026-01-05", "2026-01-06", "2026-01-07"]))
    b = pd.Series([1.0, 2.0], index=pd.to_datetime(["2026-01-06", "2026-01-07"]))
    s = paired_spread(a, b)
    assert list(s) == [5.0, 5.0]


def test_week_ending_is_friday_and_includes_event_saturday():
    idx = pd.to_datetime(["2026-02-27", "2026-02-28", "2026-03-02", "2026-03-06"])
    we = week_ending(idx)
    assert list(we.strftime("%Y-%m-%d")) == ["2026-02-27", "2026-03-06", "2026-03-06", "2026-03-06"]


def test_event_study_coefficient_is_week_mean_minus_pre_mean():
    idx = _bdays("2025-08-28", "2026-04-30")
    y = pd.Series(2.0 + _noisy(idx, 1), index=idx)
    y[idx >= config.EVENT] += np.linspace(0, 5, int((idx >= config.EVENT).sum()))
    rows = event_study(window(y))
    pre_mean = y[idx < config.EVENT].mean()
    weeks = week_ending(idx)
    for r in rows:
        wk = pd.Timestamp(r["week"])
        assert r["est"] == pytest.approx(y[weeks == wk].mean() - pre_mean, abs=1e-9)
        assert r["lo"] <= r["est"] <= r["hi"]
    assert pd.Timestamp(rows[0]["week"]) >= config.EVENT


def test_phases_are_relative_to_pre_window():
    idx = _bdays("2025-08-28", "2026-09-30")
    y = pd.Series(1.0, index=idx) + _noisy(idx, 2) * 0.01
    y[idx >= config.EVENT] += 4
    y[idx >= config.CEASEFIRE] -= 3
    y[idx >= config.ATTACKS_RESUME] += 6
    res = {r["phase"]: r["est"] for r in fit_phases(y)}
    assert res["strikes"] == pytest.approx(4, abs=0.05)
    assert res["ceasefire"] == pytest.approx(1, abs=0.05)
    assert res["attacks_resume"] == pytest.approx(7, abs=0.05)


def test_nw_lags_bounds():
    assert nw_lags(2) == 1
    assert nw_lags(300) == 5
    assert nw_lags(5) <= 3


def _estimates_frame(sample_end: str, frequency: str = "daily") -> pd.DataFrame:
    return pd.DataFrame(
        [
            {
                "pair": "Brent − WTI", "frequency": frequency, "difference": 5.0, "ci95_low": 2.0,
                "ci95_high": 8.0, "pre_mean": 4.0, "post_mean": 9.0, "n_pre": 100, "n_post": 100,
                "sample_end": sample_end,
            }
        ]
    )


def test_validation_gate_rejects_stale_daily_series():
    today = pd.Timestamp("2026-11-30")
    prices = {"brent": pd.Series([1.0], index=[pd.Timestamp("2026-11-10")])}
    sp = [Spread("Brent − WTI", "$/bbl", "daily", pd.Series([1.0], index=[pd.Timestamp("2026-11-10")]))]
    with pytest.raises(outputs.ValidationError):
        outputs.validate(prices, sp, _estimates_frame("2026-11-10"), today)


def test_validation_gate_passes_fresh_and_flags_stale_weekly():
    today = pd.Timestamp("2026-11-30")
    prices = {
        "brent": pd.Series([1.0], index=[pd.Timestamp("2026-11-27")]),
        "jet": pd.Series([1.0], index=[pd.Timestamp("2026-09-04")]),
    }
    sp = [Spread("Brent − WTI", "$/bbl", "daily", pd.Series([1.0], index=[pd.Timestamp("2026-11-27")]))]
    est = pd.concat([_estimates_frame("2026-11-27"), _estimates_frame("2026-09-04", "weekly").assign(pair="Jet crack vs Brent")])
    stale = outputs.validate(prices, sp, est, today)
    assert stale == {"Brent − WTI": False, "Jet crack vs Brent": True}


def test_validation_gate_rejects_nonfinite():
    today = pd.Timestamp("2026-11-30")
    prices = {"brent": pd.Series([1.0], index=[pd.Timestamp("2026-11-27")])}
    sp = [Spread("Brent − WTI", "$/bbl", "daily", pd.Series([1.0], index=[pd.Timestamp("2026-11-27")]))]
    est = _estimates_frame("2026-11-27").assign(difference=np.nan)
    with pytest.raises(outputs.ValidationError):
        outputs.validate(prices, sp, est, today)


def test_tex_num_formats_sign():
    assert outputs.tex_num(5.444) == "5.44"
    assert outputs.tex_num(-0.46) == r"\textminus{}0.46"
    assert outputs.tex_num(3.0, sign=True) == "+3.00"
    assert outputs.tex_num(-0.001) == "0.00"


# ── Estimate path ────────────────────────────────────────────────────────────

from src.estimate_path import MIN_POST_DAILY, estimate_path  # noqa: E402


def _path_spread(end: str = "2026-06-30", seed: int = 3) -> Spread:
    idx = _bdays("2023-01-02", end)
    y = pd.Series(3.0 + _noisy(idx, seed), index=idx)
    y[idx >= config.EVENT] += 4.0
    return Spread("Brent − WTI", "$/bbl", "daily", y)


def test_path_last_point_equals_headline():
    sp = _path_spread()
    path = estimate_path(sp)
    head = fit_level_shift(window(sp.series))
    assert path[-1]["difference"] == pytest.approx(head["difference"], abs=1e-4)
    assert path[-1]["ci95_low"] == pytest.approx(head["ci95_low"], abs=1e-4)
    assert path[-1]["date"] == sp.series.index.max().strftime("%Y-%m-%d")


def test_path_starts_after_min_post_obs():
    path = estimate_path(_path_spread())
    assert path[0]["n_post"] == MIN_POST_DAILY
    assert pd.Timestamp(path[0]["date"]) >= config.EVENT


def test_path_earlier_points_unchanged_by_future_data():
    short = estimate_path(_path_spread("2026-05-29"))
    long = estimate_path(_path_spread("2026-06-30"))
    # Same seed → identical values on the overlapping dates.
    long_by_date = {r["date"]: r for r in long}
    for r in short:
        assert long_by_date[r["date"]] == r


# ── Staleness limits by source ───────────────────────────────────────────────

def _gate(prices_last: dict[str, str], spread_end: str, today: str = "2026-12-02"):
    prices = {k: pd.Series([1.0], index=[pd.Timestamp(v)]) for k, v in prices_last.items()}
    sp = [Spread("Brent − WTI", "$/bbl", "daily", pd.Series([1.0], index=[pd.Timestamp(spread_end)]))]
    return outputs.validate(prices, sp, _estimates_frame(spread_end), pd.Timestamp(today))


def test_eia_series_8_days_old_passes_weekly_release_lag():
    # The 2 Dec 2026 failure: EIA last print Tue 24 Nov, Yahoo current.
    stale = _gate({"brent": "2026-11-24", "wti": "2026-11-24", "hh": "2026-11-24", "ulsd": "2026-12-02"}, "2026-11-24")
    assert stale == {"Brent − WTI": False}


def test_eia_series_beyond_limit_still_blocks():
    with pytest.raises(outputs.ValidationError):
        _gate({"brent": "2026-11-19", "ulsd": "2026-12-02"}, "2026-11-19")


def test_yahoo_series_keeps_7_day_limit():
    with pytest.raises(outputs.ValidationError):
        _gate({"brent": "2026-12-01", "ulsd": "2026-11-24"}, "2026-12-01")
