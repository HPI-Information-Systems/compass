#!/usr/bin/env python3
"""Profile and embedding margins of clean and misfielded cells (Figure 2): one column
per dataset, one row per signal. Also prints the shares below the default threshold.

    python -m analysis.make_margins_figure --out analysis/figures/margins.pdf
"""

import argparse
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

CLEAN_COLOR = "#4477AA"     # Paul Tol bright scheme: blue
POLLUTED_COLOR = "#AA3377"  # Paul Tol bright scheme: purple
LINE_COLOR = "0.25"         # dark grey


DATASETS = {"flights": "Flights", "movies_1": "Movies", "australian_weather": "Weather"}  # by table size
DEFAULT_THRESHOLD = -2.5  # same for every dataset
POLLUTED_ROOT = Path("data/polluted")


def load(results: pd.DataFrame, dataset: str, rate: float, seed: int) -> pd.DataFrame:
    """Margins of one run with a boolean is_polluted column."""
    runs = results[(results.dataset == dataset) & (results.rate == rate) & (results.seed == seed)
                   & (results.variant == "profile_embed") & (results.mechanisms != "swap")
                   & results.margins_path.notna()]
    if runs.empty:
        raise SystemExit(f"no profile_embed run with margins for {dataset}, rate {rate}, seed {seed}")
    run = runs.iloc[-1]
    margins = pd.read_csv(run.margins_path)
    log = pd.read_csv(POLLUTED_ROOT / run.pollution_id / "pollution_log.csv")
    sampled = set(margins.row_index)
    truth = {(r, c) for r, c in zip(log.row_index, log.column_name) if r in sampled}
    margins["is_polluted"] = [k in truth for k in zip(margins.row_index, margins.column_name)]
    return margins


def threshold_line(ax, threshold):
    ax.axvline(threshold, color=LINE_COLOR, linestyle="--", linewidth=1.2)
    lo, hi = ax.get_xlim()
    # label on the side of the line with more free space
    right = (threshold - lo) / (hi - lo) < 0.2
    ax.text(threshold, 0.97, f" {threshold}" if right else f"{threshold} ",
            transform=ax.get_xaxis_transform(), fontsize=8, color="0.45",
            va="top", ha="left" if right else "right")


def panel(ax, margins, column, bins, xlabel, title=None):
    # values outside the shared range are drawn in the outermost bins
    values = margins[column].clip(bins[0], bins[-1])
    clean = values[~margins["is_polluted"]]
    polluted = values[margins["is_polluted"]]

    ax.hist(clean, bins=bins, color=CLEAN_COLOR, alpha=0.75)
    ax.hist(polluted, bins=bins, color=POLLUTED_COLOR, alpha=0.75)
    threshold_line(ax, DEFAULT_THRESHOLD)

    ax.set_yscale("log")
    ax.set_xlim(bins[0], bins[-1])
    ax.set_xlabel(xlabel, fontsize=9)
    ax.tick_params(labelsize=8)
    if title:
        ax.set_title(title, fontsize=10, loc="left")
    for side in ("top", "right"):
        ax.spines[side].set_visible(False)


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--results", default="experiments/results.csv")
    p.add_argument("--rate", type=float, default=0.01)
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--datasets", nargs="+", default=list(DATASETS))
    p.add_argument("--out", default="analysis/figures/margins.pdf")
    # the paper's range; only Weather's long embedding tail (down to about -13) is clipped
    p.add_argument("--xlim", type=float, nargs=2, default=(-7.0, 5.0), metavar=("LO", "HI"))
    args = p.parse_args()

    results = pd.read_csv(args.results)
    loaded = [(d, load(results, d, args.rate, args.seed)) for d in args.datasets]

    # one x and one y range for all panels
    lo, hi = args.xlim
    bins = np.linspace(lo, hi, 61)
    for dataset, m in loaded:
        for c in ("profile_margin", "embed_margin"):
            outside = ((m[c] < lo) | (m[c] > hi)).mean()
            if outside:
                print(f"{DATASETS.get(dataset, dataset)} {c}: {outside:.3%} of cells outside [{lo}, {hi}], "
                      f"shown in the edge bins")

    fig, axes = plt.subplots(2, len(loaded), figsize=(7.2, 3.4), squeeze=False, sharex=True, sharey=True)
    for col, (dataset, margins) in enumerate(loaded):
        panel(axes[0][col], margins, "profile_margin", bins, "profile margin",
              DATASETS.get(dataset, dataset))
        panel(axes[1][col], margins, "embed_margin", bins, "embedding margin")
    # y range up to the next power of ten above the tallest bar
    tallest = max(p.get_height() for row in axes for ax in row for p in ax.patches)
    ymax = 10 ** np.ceil(np.log10(tallest))
    axes[0][0].set_ylim(0.7, ymax)
    for row in axes:
        row[0].set_ylabel("cells (log)", fontsize=9)
        for ax in row:
            ax.set_yticks([t for t in (1, 1e2, 1e4, 1e6) if t <= ymax])
            ax.set_xticks(np.arange(np.ceil(lo / 2) * 2, hi + 0.01, 2))
            ax.tick_params(labelbottom=True)

    handles = [plt.Rectangle((0, 0), 1, 1, color=c, alpha=0.75) for c in (CLEAN_COLOR, POLLUTED_COLOR)]
    fig.legend(handles, ["clean", "misfielded"], loc="upper right", fontsize=9,
               frameon=False, ncol=2, bbox_to_anchor=(0.99, 1.02))
    fig.tight_layout(rect=(0, 0, 1, 0.96))
    Path(args.out).parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(args.out, bbox_inches="tight")
    print(f"wrote {args.out}")

    # shares below the default threshold, quoted in Section 6.3
    for dataset, df in loaded:
        print(f"\n{DATASETS.get(dataset, dataset)}")
        for col, label in (("profile_margin", "profile"), ("embed_margin", "embedding")):
            pol = df[df["is_polluted"]][col]
            cle = df[~df["is_polluted"]][col]
            t = DEFAULT_THRESHOLD
            below = f"thr {t}: misfielded {(pol < t).mean():.1%}, clean {(cle < t).mean():.2%}"
            print(f"  {label:9s} median clean {cle.median():+.2f}, misfielded {pol.median():+.2f}  |  {below}")


if __name__ == "__main__":
    main()
