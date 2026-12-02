"""Dates, constants and environment settings for the energy-shock pipeline."""

from __future__ import annotations

import os
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parent.parent
OUTPUT_DIR = ROOT / "output"
CACHE_DIR = ROOT / ".cache"
HISTORY_DIR = ROOT / "history"
PAPER_DIR = ROOT / "paper"
PAPER_GEN_DIR = PAPER_DIR / "generated"

# Optional. Brent, WTI, Henry Hub and jet all have keyless FRED copies of the
# same EIA series, so the pipeline runs without it.
EIA_API_KEY = os.environ.get("EIA_API_KEY", "").strip()

FETCH_START = "2023-01-01"
PRE_START = pd.Timestamp("2025-08-28")
EVENT = pd.Timestamp("2026-02-28")
CEASEFIRE = pd.Timestamp("2026-04-07")
ATTACKS_RESUME = pd.Timestamp("2026-07-07")

# ISO-week seasonal normal is built from these two calendar years, which sit
# entirely before the pre-window.
SEASON_START = pd.Timestamp("2023-01-01")
SEASON_END = pd.Timestamp("2024-12-31")

# Phases of the post-window. Each is [start, next start).
PHASES = [
    ("strikes", EVENT),
    ("ceasefire", CEASEFIRE),
    ("attacks_resume", ATTACKS_RESUME),
]

# 1 MWh = 3.412 MMBtu.
MMBTU_PER_MWH = 3.412
GAL_PER_BBL = 42.0

# Validation gate: a daily series whose last print is older than this many
# calendar days blocks publication. Weekly jet gets a longer allowance.
MAX_STALENESS_DAYS = 7
MAX_STALENESS_DAYS_WEEKLY = 21
# EIA publishes its daily spot prices (Brent, WTI, Henry Hub) in a weekly
# release, so the newest print is routinely 8+ days old just before the next
# release, more around holidays. 12 days allows for that while still blocking
# a fully missed week. Every daily spread has an EIA leg, so the same limit
# sets their stale flags.
MAX_STALENESS_DAYS_EIA = 12
EIA_DAILY_KEYS = ("brent", "wti", "hh")

# EIA API: per-request timeout (seconds) and attempts before falling back.
EIA_TIMEOUT = 45
EIA_ATTEMPTS = 2

# Gulf Coast jet has no current keyless mirror (FRED's copy stopped in Sep
# 2026), so every EIA jet print the pipeline sees is kept here and committed
# by CI. When the EIA API is unreachable, jet falls back to this file rather
# than to FRED.
JET_HISTORY = HISTORY_DIR / "jet_weekly.csv"

PAIRS = [
    # (name, unit, frequency, short key used for LaTeX macros)
    ("Brent − WTI", "$/bbl", "daily", "BrentWTI"),
    ("TTF − Henry Hub", "$/MMBtu", "daily", "TTFHH"),
    ("JKM − Henry Hub", "$/MMBtu", "daily", "JKMHH"),
    ("ULSD crack vs Brent", "$/bbl", "daily", "ULSD"),
    ("Gasoline crack vs Brent", "$/bbl", "daily", "Gasoline"),
    ("Jet crack vs Brent", "$/bbl", "weekly", "Jet"),
]
CONSTANT_FX_NAME = "TTF − Henry Hub (constant pre-window FX)"
CONSTANT_FX_KEY = "TTFHHConstFX"

PAIR_KEYS = {name: key for name, _u, _f, key in PAIRS}
PAIR_KEYS[CONSTANT_FX_NAME] = CONSTANT_FX_KEY
