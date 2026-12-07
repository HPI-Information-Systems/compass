#!/usr/bin/env python
"""Score full-table runs on the rows of a row-sampled run (`eval_row_fraction` < 1),
so that LLM-only with Sol on a 10% sample compares to COMPASS on the same rows.

    python -m analysis.sample_comparison --dataset movies_1 --rates 0.01 0.05
"""

from __future__ import annotations

import argparse
from pathlib import Path

import pandas as pd

SAMPLED = "llm_only_sol"
VARIANTS = ["profile_embed", "compass", "compass_sol", SAMPLED]


def _cells(df: pd.DataFrame, rows: set) -> set:
    return {(i, c) for i, c in zip(df.row_index, df.column_name) if i in rows}


def compare(results: pd.DataFrame, dataset: str, rate: float, seed: int, threshold: float) -> pd.DataFrame:
    runs = results[(results.dataset == dataset) & (results.seed == seed) & (results.rate == rate)
                   & (results.mechanisms != "swap")]
    sampled = runs[(runs.variant == SAMPLED) & (runs.eval_row_fraction < 1)]
    if sampled.empty:
        raise SystemExit(f"no row-sampled {SAMPLED} run for {dataset}, rate {rate}, seed {seed}")
    ref = sampled.iloc[-1]
    polluted = Path("data/polluted") / ref.pollution_id
    # the same draw as in scripts/run_experiment.py
    rows = set(pd.read_csv(polluted / "polluted.csv")
               .sample(frac=ref.eval_row_fraction, random_state=seed).index)
    truth = _cells(pd.read_csv(polluted / "pollution_log.csv"), rows)

    out = []
    for variant in VARIANTS:
        v = runs[(runs.variant == variant) & (runs.pollution_id == ref.pollution_id)]
        if variant != SAMPLED:
            v = v[v.profile_margin_threshold == threshold]
        if v.empty:
            continue
        pred = _cells(pd.read_csv(v.iloc[-1].predictions_path), rows)
        tp = len(pred & truth)
        p = tp / len(pred) if pred else 0.0
        r = tp / len(truth) if truth else 0.0
        out.append({"rate": rate, "variant": variant, "precision": p, "recall": r,
                    "f1": 2 * p * r / (p + r) if p + r else 0.0, "n_errors": len(truth)})
    return pd.DataFrame(out)


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--results", default="experiments/results.csv")
    ap.add_argument("--dataset", default="movies_1")
    ap.add_argument("--rates", type=float, nargs="+", default=[0.01, 0.05])
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--threshold", type=float, default=-2.5)
    ap.add_argument("--out", default="analysis/tables/sample_comparison.csv")
    args = ap.parse_args()

    results = pd.read_csv(args.results)
    table = pd.concat([compare(results, args.dataset, r, args.seed, args.threshold) for r in args.rates])
    Path(args.out).parent.mkdir(parents=True, exist_ok=True)
    table.to_csv(args.out, index=False)
    print(table.to_string(index=False, float_format="%.3f"))


if __name__ == "__main__":
    main()
