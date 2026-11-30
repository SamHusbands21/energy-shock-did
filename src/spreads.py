"""Build the six spreads (plus the constant-FX TTF variant) from raw prices."""

from __future__ import annotations

from dataclasses import dataclass

import pandas as pd

from src import config


@dataclass
class Spread:
    name: str
    unit: str
    frequency: str
    series: pd.Series

    @property
    def key(self) -> str:
        return config.PAIR_KEYS[self.name]


def asof_fx(ttf_eur: pd.Series, eur_usd: pd.Series) -> pd.DataFrame:
    """TTF dates with the last EUR/USD close on or before that date."""
    left = ttf_eur.rename("ttf_eur").to_frame()
    left["date"] = left.index
    right = eur_usd.rename("eur_usd").to_frame()
    right["date"] = right.index
    merged = pd.merge_asof(
        left.sort_values("date"),
        right.sort_values("date"),
        on="date",
        direction="backward",
    )
    merged = merged.dropna(subset=["ttf_eur", "eur_usd"]).set_index("date")
    merged.index.name = None
    return merged


def paired_spread(left: pd.Series, right: pd.Series) -> pd.Series:
    """left − right on dates where both have a print."""
    paired = pd.concat([left.rename("l"), right.rename("r")], axis=1, join="inner").dropna()
    return (paired["l"] - paired["r"]).sort_index()


def pre_window_fx(eur_usd: pd.Series) -> float:
    pre = eur_usd[(eur_usd.index >= config.PRE_START) & (eur_usd.index < config.EVENT)]
    if pre.empty:
        raise RuntimeError("No EUR/USD observations in the pre-window.")
    return float(pre.mean())


def build_spreads(prices: dict[str, pd.Series]) -> tuple[list[Spread], float]:
    brent, wti, hh = prices["brent"], prices["wti"], prices["hh"]
    gal = config.GAL_PER_BBL

    ttf_fx = asof_fx(prices["ttf_eur"], prices["eur_usd"])
    ttf_usd = ttf_fx["ttf_eur"] * ttf_fx["eur_usd"] / config.MMBTU_PER_MWH
    fx_bar = pre_window_fx(prices["eur_usd"])
    ttf_usd_const = prices["ttf_eur"] * fx_bar / config.MMBTU_PER_MWH

    # Jet is weekly (EIA weeks end Friday). Brent is averaged inside the same
    # Friday-ending week so both legs cover the same days.
    brent_w = brent.resample("W-FRI").mean()
    jet_w = prices["jet"].resample("W-FRI").mean()
    jet_crack = (jet_w * gal - brent_w).dropna().sort_index()

    units = {name: (unit, freq) for name, unit, freq, _k in config.PAIRS}
    raw = {
        "Brent − WTI": paired_spread(brent, wti),
        "TTF − Henry Hub": paired_spread(ttf_usd, hh),
        "JKM − Henry Hub": paired_spread(prices["jkm"], hh),
        "ULSD crack vs Brent": paired_spread(prices["ulsd"] * gal, brent),
        "Gasoline crack vs Brent": paired_spread(prices["gasoline"] * gal, brent),
        "Jet crack vs Brent": jet_crack,
    }
    spreads = [Spread(n, *units[n], s) for n, s in raw.items()]
    spreads.append(Spread(config.CONSTANT_FX_NAME, "$/MMBtu", "daily", paired_spread(ttf_usd_const, hh)))

    for sp in spreads:
        if sp.series.empty:
            raise RuntimeError(f"{sp.name} spread is empty after alignment.")
        print(f"  spread {sp.name}: {sp.series.index.min().date()} → {sp.series.index.max().date()} ({len(sp.series)} obs)")
    return spreads, fx_bar
