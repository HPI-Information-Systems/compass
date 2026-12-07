#!/usr/bin/env python
"""Layer-1 F1 against the threshold, from the saved margins (Figure 3, Section 6.5).

Margins do not depend on the threshold, so one run per pollution gives the whole
curve. Writes curves.csv, choices.csv (tuned, leave-one-dataset-out and default
threshold per dataset) and f1_vs_threshold.pdf.

    python -m analysis.threshold_study --out analysis/thresholds
"""

from __future__ import annotations

import argparse
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

THRESHOLDS = np.round(np.arange(-4.0, 0.01, 0.1), 2)
DEFAULT = -2.5
POLLUTED_ROOT = Path("data/polluted")


def margin_runs(results: pd.DataFrame) -> pd.DataFrame:
    runs = results[(results.variant == "profile_embed") & results.margins_path.notna()]
    runs = runs[runs.margins_path.astype(str) != ""]
    return runs.drop_duplicates("pollution_id", keep="last")


def curve(margins: pd.DataFrame, log: pd.DataFrame) -> pd.DataFrame:
    sampled_rows = set(margins.row_index)
    truth = {(r, c) for r, c in zip(log.row_index, log.column_name) if r in sampled_rows}
    is_true = np.array([(r, c) in truth for r, c in zip(margins.row_index, margins.column_name)])
    score = np.minimum(margins.profile_margin.to_numpy(), margins.embed_margin.to_numpy())
    rows = []
    for t in THRESHOLDS:
        flagged = score < t
        tp = int((flagged & is_true).sum())
        p = tp / flagged.sum() if flagged.sum() else 0.0
        r = tp / is_true.sum() if is_true.sum() else 0.0
        rows.append({"threshold": t, "precision": p, "recall": r,
                     "f1": 2 * p * r / (p + r) if p + r else 0.0})
    return pd.DataFrame(rows)


def all_curves(results: pd.DataFrame) -> pd.DataFrame:
    parts = []
    for run in margin_runs(results).itertuples():
        margins = pd.read_csv(run.margins_path)
        log = pd.read_csv(POLLUTED_ROOT / run.pollution_id / "pollution_log.csv")
        c = curve(margins, log)
        parts.append(c.assign(dataset=run.dataset, rate=run.rate, seed=run.seed,
                              mechanisms=run.mechanisms))
    return pd.concat(parts, ignore_index=True)


def choices(curves: pd.DataFrame) -> pd.DataFrame:
    mean = curves.groupby(["dataset", "threshold"]).f1.mean().unstack("threshold")
    rows = []
    for dataset in mean.index:
        others = mean.drop(index=dataset).mean()
        lodo_t = others.idxmax() if len(mean) > 1 else np.nan
        tuned_t = mean.loc[dataset].idxmax()
        rows.append({
            "dataset": dataset,
            "tuned_threshold": tuned_t, "tuned_f1": mean.loc[dataset, tuned_t],
            "lodo_threshold": lodo_t, "lodo_f1": mean.loc[dataset].get(lodo_t, np.nan),
            "default_threshold": DEFAULT, "default_f1": mean.loc[dataset, DEFAULT],
        })
    return pd.DataFrame(rows)


CURVE_COLOR = "#4477AA"  # lighter shades = lower rates
NAMES = {"movies_1": "Movies", "flights": "Flights", "australian_weather": "Weather"}
ORDER = ["flights", "movies_1", "australian_weather"]  # by table size
LINE_COLOR = "0.25"


def _shade(hex_color: str, t: float) -> tuple:
    """Mix with white: t=0 the color itself, t=1 white."""
    rgb = np.array([int(hex_color[i:i + 2], 16) for i in (1, 3, 5)]) / 255
    return tuple(rgb + (1 - rgb) * t)


def plot(curves: pd.DataFrame, path: Path) -> None:
    datasets = [d for d in ORDER if d in set(curves.dataset)]
    rates = sorted(curves.rate.unique())
    shades = np.linspace(0.55, 0.0, len(rates)) if len(rates) > 1 else [0.0]
    fig, axes = plt.subplots(1, len(datasets), figsize=(7.2, 2.2), sharex=True, sharey=True, squeeze=False)
    for ax, dataset in zip(axes[0], datasets):
        ax.axvline(DEFAULT, color=LINE_COLOR, linestyle="--", linewidth=0.8, zorder=0)
        for rate, shade in zip(rates, shades):
            g = curves[(curves.dataset == dataset) & (curves.rate == rate)]
            m = g.groupby("threshold").f1.mean()
            color = _shade(CURVE_COLOR, shade)
            ax.plot(m.index, m.values, color=color, linewidth=1.2, label=f"{rate:.0%}")
            best = m.idxmax()
            ax.plot(best, m[best], "o", color=color, markersize=3.5, markeredgecolor="white",
                    markeredgewidth=0.6, zorder=3)
        ax.set_title(NAMES.get(dataset, dataset), fontsize=10, loc="left")
        ax.set_xlabel("threshold", fontsize=9)
        ax.set_ylim(0, 1)
        ax.tick_params(labelsize=8)
        for side in ("top", "right"):
            ax.spines[side].set_visible(False)
    axes[0][0].set_ylabel("Layer-1 F1 (no LLM)", fontsize=9)
    handles = [plt.Line2D([], [], color=_shade(CURVE_COLOR, s), linewidth=1.2) for s in shades]
    axes[0][-1].legend(handles, [f"{r:.0%}" for r in rates], title="misfielded", title_fontsize=7,
                       fontsize=7, frameon=False, loc="upper right")
    fig.tight_layout()
    fig.savefig(path, bbox_inches="tight")


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--results", default="experiments/results.csv")
    ap.add_argument("--out", default="analysis/thresholds")
    args = ap.parse_args()

    results = pd.read_csv(args.results)
    results = results[results.mechanisms == "insertion,swap,shift"]
    curves = all_curves(results)
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    curves.to_csv(out / "curves.csv", index=False)
    table = choices(curves)
    table.to_csv(out / "choices.csv", index=False)
    plot(curves, out / "f1_vs_threshold.pdf")
    print(table.round(3).to_string(index=False))


if __name__ == "__main__":
    main()
