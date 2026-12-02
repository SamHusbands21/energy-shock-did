"""
Daily run: fetch → spreads → estimates → validation gate → outputs.

    python -m src.pipeline             # live fetch
    python -m src.pipeline --offline   # reuse .cache/ from the last live fetch

Fails loudly. Nothing is written to output/, history/ or paper/generated/
unless every estimate has been computed and the validation gate passes.
"""

from __future__ import annotations

import argparse
import sys

import pandas as pd

from src import config, outputs
from src.estimate import estimate_all, phases_all
from src.estimate_path import estimate_path_all
from src.event_study import event_study_all
from src.fetch import load_prices, save_jet_history
from src.spreads import build_spreads


def run(offline: bool = False, run_date: str | None = None) -> dict:
    run_date = run_date or outputs.today_iso()
    today = pd.Timestamp(run_date)
    prices, sources = load_prices(run_date, offline=offline)
    for name, s in prices.items():
        if s.index.max() < config.EVENT:
            raise RuntimeError(f"{name} ends {s.index.max().date()}, before {config.EVENT.date()}.")

    print("Building spreads…")
    spreads, fx_bar = build_spreads(prices)

    print("Estimating…")
    estimates = estimate_all(spreads)
    phases = phases_all(spreads)
    es_raw, es_deseas = event_study_all(spreads)
    est_path = estimate_path_all(spreads)

    print("Validating…")
    stale = outputs.validate(prices, spreads, estimates, today)

    print("Writing outputs…")
    config.OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    history = outputs.update_history(estimates, run_date)
    save_jet_history(prices["jet"])
    outputs.write_csv(estimates)
    payload = outputs.write_json(estimates, phases, es_raw, es_deseas, est_path, spreads, history, stale, sources, fx_bar, run_date)
    outputs.chart_spreads(spreads, estimates, "energy_spreads")
    outputs.chart_event_study(es_raw, spreads, "energy_event_study")
    outputs.chart_estimate_path(est_path, spreads, "energy_estimate_path")
    outputs.write_tex(estimates, phases, sources, fx_bar, run_date)

    show = estimates[["pair", "pre_mean", "post_mean", "difference", "ci95_low", "ci95_high", "pre_trend_per_30d", "deseason_difference"]]
    print("\n" + show.round(2).to_string(index=False))
    return payload


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--offline", action="store_true", help="reuse cached prices from .cache/")
    parser.add_argument("--run-date", help="override today's date (YYYY-MM-DD)")
    args = parser.parse_args(argv)
    try:
        run(offline=args.offline, run_date=args.run_date)
    except outputs.ValidationError as exc:
        print(f"\n{exc}", file=sys.stderr)
        return 2
    return 0


if __name__ == "__main__":
    sys.exit(main())
