"""Validation gate, history, website JSON, charts and LaTeX fragments."""

from __future__ import annotations

import json
import math
from datetime import date

import matplotlib

matplotlib.use("Agg")

import matplotlib.dates as mdates
import matplotlib.pyplot as plt
import pandas as pd
from matplotlib.lines import Line2D
from matplotlib.patches import Patch

from src import config
from src.event_study import weekly_means
from src.spreads import Spread

INK = "#1f2937"
BAND = "#1F497D"
EVENT_C = "#1F497D"
MUTED = "#737373"
GRID = "#E5E7EB"

plt.rcParams.update(
    {
        "font.family": "serif",
        "font.size": 8,
        "axes.edgecolor": "#9CA3AF",
        "axes.linewidth": 0.6,
        "axes.spines.top": False,
        "axes.spines.right": False,
        "xtick.color": "#4B5563",
        "ytick.color": "#4B5563",
    }
)


# ── Validation gate ──────────────────────────────────────────────────────────

class ValidationError(RuntimeError):
    pass


def validate(
    prices: dict[str, pd.Series],
    spreads: list[Spread],
    estimates: pd.DataFrame,
    today: pd.Timestamp,
) -> dict[str, bool]:
    """
    Raise ValidationError if the run must not publish. Returns {pair: stale}
    for the soft check on the weekly jet series, which is published with a
    stale flag rather than blocking the other five spreads.
    """
    problems = []
    for key, s in prices.items():
        if key == "jet":
            continue
        age = (today - s.index.max()).days
        limit = config.MAX_STALENESS_DAYS_EIA if key in config.EIA_DAILY_KEYS else config.MAX_STALENESS_DAYS
        if age > limit:
            problems.append(f"{key} last print {s.index.max().date()} is {age} days old")
    for sp in spreads:
        if sp.series.empty:
            problems.append(f"{sp.name} is empty")
    for rec in estimates.itertuples(index=False):
        vals = [rec.difference, rec.ci95_low, rec.ci95_high, rec.pre_mean, rec.post_mean]
        if any(not math.isfinite(v) for v in vals):
            problems.append(f"{rec.pair}: non-finite estimate")
        elif not rec.ci95_low <= rec.difference <= rec.ci95_high:
            problems.append(f"{rec.pair}: estimate outside its interval")
        if rec.n_pre < 10 or rec.n_post < 10:
            problems.append(f"{rec.pair}: too few observations (pre={rec.n_pre}, post={rec.n_post})")
    if problems:
        raise ValidationError("Not publishing:\n  " + "\n  ".join(problems))

    stale = {}
    for rec in estimates.itertuples(index=False):
        limit = config.MAX_STALENESS_DAYS_WEEKLY if rec.frequency == "weekly" else config.MAX_STALENESS_DAYS_EIA
        stale[rec.pair] = (today - pd.Timestamp(rec.sample_end)).days > limit
    for pair, flag in stale.items():
        if flag:
            print(f"  WARNING: {pair} is stale (last obs older than allowed); published with stale flag.")
    return stale


# ── History ──────────────────────────────────────────────────────────────────

HISTORY_COLS = ["run_date", "pair", "sample_end", "difference", "ci95_low", "ci95_high", "deseason_difference"]


def update_history(estimates: pd.DataFrame, run_date: str) -> pd.DataFrame:
    path = config.HISTORY_DIR / "estimates_history.csv"
    new = estimates.assign(run_date=run_date)[HISTORY_COLS]
    if path.exists():
        old = pd.read_csv(path, encoding="utf-8")
        old = old[old["run_date"] != run_date]
        hist = pd.concat([old, new], ignore_index=True)
    else:
        hist = new
    hist = hist.sort_values(["run_date", "pair"]).reset_index(drop=True)
    config.HISTORY_DIR.mkdir(parents=True, exist_ok=True)
    hist.to_csv(path, index=False, encoding="utf-8", float_format="%.4f")
    return hist


# ── Website JSON ─────────────────────────────────────────────────────────────

def _clean_num(v):
    if isinstance(v, float):
        return round(v, 4) if math.isfinite(v) else None
    return v


def _round_floats(obj):
    """Round every float in a nested structure to 4 dp; NaN/inf → None."""
    if isinstance(obj, dict):
        return {k: _round_floats(v) for k, v in obj.items()}
    if isinstance(obj, list):
        return [_round_floats(v) for v in obj]
    return _clean_num(obj)


def _records(frame: pd.DataFrame) -> list[dict]:
    return [{k: _clean_num(v) for k, v in row.items()} for row in frame.to_dict(orient="records")]


def write_json(
    estimates: pd.DataFrame,
    phases: list[dict],
    es_raw: dict,
    es_deseas: dict,
    est_path: dict,
    spreads: list[Spread],
    history: pd.DataFrame,
    stale: dict[str, bool],
    sources: dict[str, str],
    fx_bar: float,
    run_date: str,
) -> dict:
    headline = estimates.drop(columns=["key"]).copy()
    headline["stale"] = headline["pair"].map(stale).fillna(False)
    payload = {
        "last_updated": run_date,
        "event_dates": {
            "pre_start": config.PRE_START.date().isoformat(),
            "strikes": config.EVENT.date().isoformat(),
            "ceasefire": config.CEASEFIRE.date().isoformat(),
            "attacks_resume": config.ATTACKS_RESUME.date().isoformat(),
        },
        "pre_window_eur_usd": fx_bar,
        "headline": _records(headline),
        "phases": phases,
        "event_study": es_raw,
        "event_study_deseason": es_deseas,
        "estimate_path": est_path,
        "weekly_spreads": {sp.name: weekly_means(sp.series) for sp in spreads if sp.name != config.CONSTANT_FX_NAME},
        "history": _records(history),
        "sources": sources,
    }
    payload = _round_floats(payload)
    path = config.OUTPUT_DIR / "energy_did.json"
    path.write_text(json.dumps(payload, ensure_ascii=False, separators=(",", ":")), encoding="utf-8")
    return payload


# ── Charts ───────────────────────────────────────────────────────────────────

def _event_lines(ax) -> None:
    ax.axvline(config.EVENT, color=EVENT_C, linewidth=1.0)
    ax.axvline(config.CEASEFIRE, color=MUTED, linewidth=0.9, linestyle="--")
    ax.axvline(config.ATTACKS_RESUME, color=MUTED, linewidth=0.9, linestyle=":")


def _format_axis(ax, title: str, unit: str) -> None:
    ax.set_title(title, loc="left", fontsize=9, pad=4)
    ax.set_ylabel(unit, fontsize=8)
    ax.grid(axis="y", color=GRID, linewidth=0.6)
    ax.set_axisbelow(True)
    ax.xaxis.set_major_locator(mdates.MonthLocator(interval=3))
    ax.xaxis.set_major_formatter(mdates.DateFormatter("%b %y"))


def _event_handles() -> list:
    return [
        Line2D([0], [0], color=EVENT_C, lw=1.0, label="Strikes, 28 Feb 2026"),
        Line2D([0], [0], color=MUTED, lw=0.9, ls="--", label="Ceasefire, 7 Apr"),
        Line2D([0], [0], color=MUTED, lw=0.9, ls=":", label="Shipping attacks resume, 7 Jul"),
    ]


def chart_spreads(spreads: list[Spread], estimates: pd.DataFrame, stem: str) -> None:
    chart = [sp for sp in spreads if sp.name != config.CONSTANT_FX_NAME]
    est = estimates.set_index("pair")
    fig, axes = plt.subplots(3, 2, figsize=(7.2, 7.0), sharex=True)
    for ax, sp in zip(axes.ravel(), chart):
        wk = pd.DataFrame(weekly_means(sp.series))
        x = pd.to_datetime(wk["week"])
        ax.plot(x, wk["value"], color=INK, linewidth=1.2)
        row = est.loc[sp.name]
        ax.hlines(row.pre_mean, config.PRE_START, config.EVENT, color=BAND, linewidth=1.0, alpha=0.6)
        ax.hlines(row.post_mean, config.EVENT, x.max(), color=BAND, linewidth=1.0, alpha=0.6)
        _event_lines(ax)
        _format_axis(ax, sp.name, sp.unit)
    handles = [Line2D([0], [0], color=INK, lw=1.2, label="Weekly mean"),
               Line2D([0], [0], color=BAND, lw=1.0, alpha=0.6, label="Pre / post window mean")] + _event_handles()
    fig.legend(handles=handles, loc="lower center", ncol=3, frameon=False, fontsize=7.5)
    fig.tight_layout(rect=(0, 0.06, 1, 1))
    _save(fig, stem)


def chart_event_study(es: dict, spreads: list[Spread], stem: str) -> None:
    units = {sp.name: sp.unit for sp in spreads}
    fig, axes = plt.subplots(3, 2, figsize=(7.2, 7.0), sharex=True)
    for ax, (pair, rows) in zip(axes.ravel(), es.items()):
        frame = pd.DataFrame(rows)
        x = pd.to_datetime(frame["week"])
        ax.fill_between(x, frame["lo"], frame["hi"], color=BAND, alpha=0.18, linewidth=0)
        ax.plot(x, frame["est"], color=INK, linewidth=1.2)
        ax.axhline(0, color="#9CA3AF", linewidth=0.7)
        ax.axvline(config.CEASEFIRE, color=MUTED, linewidth=0.9, linestyle="--")
        ax.axvline(config.ATTACKS_RESUME, color=MUTED, linewidth=0.9, linestyle=":")
        _format_axis(ax, pair, units[pair])
        ax.xaxis.set_major_locator(mdates.MonthLocator(interval=2))
    handles = [Line2D([0], [0], color=INK, lw=1.2, label="Weekly effect vs pre-window mean"),
               Patch(color=BAND, alpha=0.18, label="95% Newey–West interval")] + _event_handles()[1:]
    fig.legend(handles=handles, loc="lower center", ncol=2, frameon=False, fontsize=7.5)
    fig.tight_layout(rect=(0, 0.06, 1, 1))
    _save(fig, stem)


def chart_estimate_path(est_path: dict, spreads: list[Spread], stem: str) -> None:
    units = {sp.name: sp.unit for sp in spreads}
    fig, axes = plt.subplots(3, 2, figsize=(7.2, 7.0), sharex=True)
    for ax, (pair, rows) in zip(axes.ravel(), est_path.items()):
        frame = pd.DataFrame(rows)
        x = pd.to_datetime(frame["date"])
        ax.fill_between(x, frame["ci95_low"], frame["ci95_high"], color=BAND, alpha=0.18, linewidth=0)
        ax.plot(x, frame["difference"], color=INK, linewidth=1.2)
        ax.axhline(0, color="#9CA3AF", linewidth=0.7)
        ax.axvline(config.CEASEFIRE, color=MUTED, linewidth=0.9, linestyle="--")
        ax.axvline(config.ATTACKS_RESUME, color=MUTED, linewidth=0.9, linestyle=":")
        _format_axis(ax, pair, units[pair])
        ax.xaxis.set_major_locator(mdates.MonthLocator(interval=2))
    handles = [Line2D([0], [0], color=INK, lw=1.2, label="Headline estimate using data to that date"),
               Patch(color=BAND, alpha=0.18, label="95% Newey–West interval")] + _event_handles()[1:]
    fig.legend(handles=handles, loc="lower center", ncol=2, frameon=False, fontsize=7.5)
    fig.tight_layout(rect=(0, 0.06, 1, 1))
    _save(fig, stem)


def _save(fig, stem: str) -> None:
    fig.savefig(config.OUTPUT_DIR / f"{stem}.png", dpi=170)
    config.PAPER_GEN_DIR.mkdir(parents=True, exist_ok=True)
    fig.savefig(config.PAPER_GEN_DIR / f"{stem}.pdf")
    plt.close(fig)


# ── LaTeX fragments ──────────────────────────────────────────────────────────

def tex_num(v: float, digits: int = 2, sign: bool = False) -> str:
    if v is None or (isinstance(v, float) and not math.isfinite(v)):
        return "--"
    s = f"{abs(v):.{digits}f}"
    if v < 0 and float(s) != 0:
        return r"\textminus{}" + s
    return ("+" + s) if sign else s


def _tex_escape(s: str) -> str:
    return s.replace("&", r"\&").replace("$", r"\$").replace("%", r"\%").replace("_", r"\_").replace("−", "--").replace("–", "--").replace("→", r"$\rightarrow$")


def _tex_date(iso: str) -> str:
    d = pd.Timestamp(iso)
    return f"{d.day} {d.strftime('%B %Y')}"


PHASE_TEX = {"strikes": "Strikes", "ceasefire": "Ceasefire", "attacks_resume": "Attacks"}


def write_tex(estimates: pd.DataFrame, phases: list[dict], sources: dict[str, str], fx_bar: float, run_date: str) -> None:
    out = config.PAPER_GEN_DIR
    out.mkdir(parents=True, exist_ok=True)
    daily_ends = estimates.loc[estimates["frequency"] == "daily", "sample_end"]
    lines = [
        "% Generated by src/outputs.py. Do not edit.",
        rf"\newcommand{{\RunDate}}{{{_tex_date(run_date)}}}",
        rf"\newcommand{{\LastObs}}{{{_tex_date(daily_ends.max())}}}",
        rf"\newcommand{{\PreFX}}{{{fx_bar:.4f}}}",
    ]
    for rec in estimates.itertuples(index=False):
        k = rec.key
        macros = {
            "Effect": tex_num(rec.difference),
            "Lo": tex_num(rec.ci95_low),
            "Hi": tex_num(rec.ci95_high),
            "Pre": tex_num(rec.pre_mean),
            "Post": tex_num(rec.post_mean),
            "Deseas": tex_num(rec.deseason_difference),
            "DeseasLo": tex_num(rec.deseason_ci95_low),
            "DeseasHi": tex_num(rec.deseason_ci95_high),
            "Trend": tex_num(rec.pre_trend_per_30d),
            "TrendLo": tex_num(rec.pre_trend_ci95_low),
            "TrendHi": tex_num(rec.pre_trend_ci95_high),
            "NPre": str(rec.n_pre),
            "NPost": str(rec.n_post),
            "End": _tex_date(rec.sample_end),
            "PctPre": tex_num(100 * rec.difference / rec.pre_mean, 0) if rec.pre_mean else "--",
        }
        lines += [rf"\newcommand{{\{k}{m}}}{{{v}}}" for m, v in macros.items()]
    for rec in phases:
        k = config.PAIR_KEYS[rec["pair"]] + "Phase" + PHASE_TEX[rec["phase"]]
        lines.append(rf"\newcommand{{\{k}}}{{{tex_num(rec['est'])}}}")
    (out / "numbers.tex").write_text("\n".join(lines) + "\n", encoding="utf-8")

    # Headline table body.
    rows = []
    for rec in estimates.itertuples(index=False):
        name = _tex_escape(rec.pair).replace(" (constant pre-window FX)", r"\textsuperscript{a}")
        rows.append(
            f"{name} & {_tex_escape(rec.unit)} & {tex_num(rec.pre_mean)} & {tex_num(rec.post_mean)} & "
            f"\\textbf{{{tex_num(rec.difference, sign=True)}}} & [{tex_num(rec.ci95_low)}, {tex_num(rec.ci95_high)}] & "
            f"{tex_num(rec.pre_trend_per_30d)} & {tex_num(rec.deseason_difference, sign=True)} \\\\"
        )
    (out / "table_headline.tex").write_text("\n".join(rows) + "\n", encoding="utf-8")

    # Phase table body: one row per pair, columns = phases.
    by_pair: dict[str, dict] = {}
    for rec in phases:
        by_pair.setdefault(rec["pair"], {})[rec["phase"]] = rec
    rows = []
    for pair, recs in by_pair.items():
        cells = []
        for phase, _ in config.PHASES:
            r = recs.get(phase)
            cells.append(f"{tex_num(r['est'], sign=True)} [{tex_num(r['lo'])}, {tex_num(r['hi'])}]" if r else "--")
        rows.append(f"{_tex_escape(pair)} & " + " & ".join(cells) + r" \\")
    (out / "table_phases.tex").write_text("\n".join(rows) + "\n", encoding="utf-8")

    # Sample appendix.
    rows = [
        f"{_tex_escape(rec.pair).replace('(constant pre-window FX)', '(const. FX)')} & {rec.frequency} & {rec.sample_start} & {rec.sample_end} & {rec.n_pre} & {rec.n_post} & {rec.hac_lags} \\\\"
        for rec in estimates.itertuples(index=False)
    ]
    (out / "table_sample.tex").write_text("\n".join(rows) + "\n", encoding="utf-8")

    # Sources appendix.
    from src.fetch import SERIES

    rows = [f"{_tex_escape(SERIES[k][0])} & {_tex_escape(src)} \\\\" for k, src in sources.items()]
    (out / "table_sources.tex").write_text("\n".join(rows) + "\n", encoding="utf-8")


def write_csv(estimates: pd.DataFrame) -> None:
    estimates.drop(columns=["key"]).to_csv(config.OUTPUT_DIR / "energy_did_estimates.csv", index=False, encoding="utf-8")


def today_iso() -> str:
    return date.today().isoformat()
