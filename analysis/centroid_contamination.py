#!/usr/bin/env python
"""Share of misfielded values among the values sampled for each embedding centroid
(Limitations). Reproduces the detector's sample for every cached pollution.

    python -m analysis.centroid_contamination --out analysis/tables/centroid_contamination.csv
"""

from __future__ import annotations

import argparse
from pathlib import Path

import pandas as pd
import yaml

from detection.detectors.compass_detector import _sample_values

POLLUTED_ROOT = Path("data/polluted")


def contamination(polluted: pd.DataFrame, log: pd.DataFrame, n: int, seed: int) -> pd.DataFrame:
    rows = []
    bad_cells = log.groupby("column_name").row_index.apply(set).to_dict()
    for col in polluted.columns:
        bad = bad_cells.get(col, set())
        values = polluted[col].dropna().astype(str)
        clean_values = set(values[~values.index.isin(bad)])
        sample = _sample_values(polluted[col], n, seed)
        misfielded = [v for v in sample if v not in clean_values]
        rows.append({"column": col, "n_unique": values.nunique(), "sampled": len(sample),
                     "misfielded_in_sample": len(misfielded),
                     "share_in_sample": len(misfielded) / len(sample) if sample else 0.0,
                     "share_of_cells": len(bad) / len(polluted)})
    return pd.DataFrame(rows)


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--n", type=int, default=20, help="embedding_value_sample")
    ap.add_argument("--out", default=None)
    args = ap.parse_args()

    parts = []
    for d in sorted(POLLUTED_ROOT.iterdir()):
        cfg_path = d / "config.yaml"
        if not cfg_path.exists():
            continue
        cfg = yaml.safe_load(open(cfg_path))
        polluted = pd.read_csv(d / "polluted.csv")
        log = pd.read_csv(d / "pollution_log.csv")
        part = contamination(polluted, log, args.n, cfg.get("seed", 0))
        parts.append(part.assign(pollution_id=d.name, dataset=cfg["dataset"],
                                 rate=cfg["pollution"]["rate"],
                                 mechanisms=",".join(cfg["pollution"]["mechanisms"])))
    df = pd.concat(parts, ignore_index=True)
    summary = df.groupby(["dataset", "mechanisms", "rate"]).agg(
        cells_polluted=("share_of_cells", "mean"),
        sample_misfielded=("share_in_sample", "mean"),
        worst_column=("share_in_sample", "max"),
    )
    print(summary.round(3).to_string())
    if args.out:
        Path(args.out).parent.mkdir(parents=True, exist_ok=True)
        df.to_csv(args.out, index=False)


if __name__ == "__main__":
    main()
