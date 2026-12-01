# Energy Shock Tracker

A daily-updated difference-in-differences estimate of how six energy price spreads moved after the US–Israeli strikes on Iran that began on **28 February 2026**.

**Pipeline:** public price data → spreads → pre/post DiD, weekly event study and phase split → validation gate → website JSON, charts and a LaTeX paper, rebuilt every weekday.

- Live tracker: <https://samhusbands21.github.io/energy.html>
- Project paper (PDF, regenerated daily): <https://samhusbands21.github.io/energy-paper.html>

## The spreads

| Spread | Exposed leg | Benchmark | Unit |
|---|---|---|---|
| Brent − WTI | Seaborne crude | US inland crude | $/bbl |
| TTF − Henry Hub | European gas (EUR/MWh → $/MMBtu at daily EUR/USD) | US gas | $/MMBtu |
| JKM − Henry Hub | Asian LNG | US gas | $/MMBtu |
| ULSD crack | NY Harbor diesel | Brent | $/bbl |
| Gasoline crack | RBOB gasoline | Brent | $/bbl |
| Jet crack (weekly) | US Gulf Coast jet | Brent (same-week mean) | $/bbl |

## Method in brief

Each outcome is already a difference between two prices, so the post-minus-pre change in its mean is a difference in differences: the move in the exposed leg net of the move in the benchmark.

```
s_t = α + β·1[t ≥ 28 Feb 2026] + ε_t        (window: 28 Aug 2025 → latest)
```

- **Inference:** Newey–West (Bartlett) standard errors with lag length ⌊4(T/100)^(2/9)⌋.
- **Checks:**
  - the spread's slope inside the pre-window
  - a re-estimate after removing the 2023–2024 same-ISO-week mean
  - TTF at a fixed pre-window EUR/USD
- **Event study:** one dummy per post-event Friday-ending week, with the pre-window as the baseline.
- **Phases:** separate dummies from the strikes (28 Feb), the ceasefire (7 Apr) and the resumption of shipping attacks (7 Jul).

This is a single-series design with no panel of control units, and the benchmark legs were affected too. The estimates are relative effects on spreads, not total effects on prices. The paper covers the limitations in full.

## Structure

```
src/
  config.py       dates, constants, pairs
  yahoo.py        Yahoo Finance chart-API client (futures, FX)
  fetch.py        EIA API (optional key) + FRED fallback + Yahoo; .cache/ for --offline
  spreads.py      spread construction, as-of FX join
  estimate.py     level shift, pre-trend, deseasonalisation, phases
  event_study.py  weekly event study, weekly means
  outputs.py      validation gate, history, JSON, charts, LaTeX fragments
  pipeline.py     daily entry point
paper/
  paper.tex       the paper; every number comes from generated/numbers.tex
  refs.bib
history/
  estimates_history.csv   one row per run per spread (committed by CI)
tests/                    pytest
.github/workflows/daily.yml
```

## Running locally

Requires **Python 3.15**. Runtime dependencies are pinned in `requirements.txt`;
`requirements-dev.txt` adds the test tools.

```bash
py -3.15 -m venv .venv                       # Windows; elsewhere: python3.15 -m venv .venv
.venv\Scripts\activate                       # elsewhere: source .venv/bin/activate
pip install -r requirements-dev.txt
python -m pytest -q tests
python -m src.pipeline              # live fetch → output/, history/, paper/generated/
python -m src.pipeline --offline    # reuse .cache/ from the last live fetch
cd paper && latexmk -pdf paper.tex  # compile the paper
```

`EIA_API_KEY` is optional. Without it, Brent, WTI and Henry Hub come from FRED's copies of the same EIA series. The Gulf Coast jet series on FRED lags by several weeks, though, so a key keeps the jet crack current. Get a free key at <https://www.eia.gov/opendata/register.php>.

## Automation

`.github/workflows/daily.yml` runs at 22:30 UTC on weekdays. It runs the tests, then the pipeline, then compiles the paper. It commits `history/` back to this repo and pushes the JSON, charts and PDF to the website repo.

The validation gate stops publication in three cases:
- any daily input is more than 7 days stale
- a spread is empty
- an estimate is non-finite or outside its own interval

A stale weekly jet series is published with a `stale` flag instead of blocking the run.

Repository secrets:

| Secret | Purpose |
|---|---|
| `WEBSITE_DEPLOY_TOKEN` | push access to `SamHusbands21.github.io` |
| `EIA_API_KEY` | optional; keeps jet current |

## Data

All inputs are public: EIA (via its API or FRED) and front-month futures and FX closes from Yahoo Finance. This repo does not redistribute raw price data; it publishes derived spreads and estimates.

## Licence

MIT
