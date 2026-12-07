#!/usr/bin/env python
"""Paper tables from experiments/results.csv (valid runs; mean and std over seeds).

- main_comparison: Table 3
- ablation: Table 4
- llm_choice: Table 5 (seed 0)
- llm_pairs: LLM effect and perfect-verifier ceiling 2R/(1+R) (Section 6.3)
- llm_volume, llm_only: LLM requests and tokens (Section 6.5)
- srfn: srFn vs. COMPASS on mixed and swap-only pollution (Section 6.1)

"Tuned" settings are chosen with the pollution log, an upper bound.

    python -m analysis.paper_tables --out analysis/tables
"""

from __future__ import annotations

import argparse
from pathlib import Path

import pandas as pd

VARIANTS = ["profile_only", "embed_only", "profile_embed", "compass", "raha"]
METRICS = ["precision", "recall", "f1", "source_column_accuracy"]
SETTING = ["dataset", "rate", "profile_margin_threshold"]
DEFAULT_THRESHOLD = -2.5
MIXED = "insertion,swap,shift"


def load(path: str) -> pd.DataFrame:
    df = pd.read_csv(path)
    df = df[df["valid"].astype(str) == "True"]
    # a run resubmitted while its first attempt was still running can appear twice
    key = ["pollution_id", "variant", "profile_margin_threshold"]
    key += [c for c in ("srfn_k", "srfn_min_gain") if c in df]
    return df.drop_duplicates(key, keep="last")


def _mean_std(group: pd.DataFrame, cols: list[str]) -> pd.Series:
    out = {"n_seeds": group["seed"].nunique()}
    for c in cols:
        out[c] = group[c].mean()
        out[c + "_std"] = group[c].std(ddof=1)
    return pd.Series(out)


def ablation(df: pd.DataFrame, rate: float) -> pd.DataFrame:
    d = df[df.rate == rate]
    rows = []
    for dataset in d.dataset.unique():
        for variant in VARIANTS:
            v = d[(d.dataset == dataset) & (d.variant == variant)]
            if v.empty:
                continue
            if variant == "raha":  # no threshold
                rows.append({"dataset": dataset, "variant": variant, "choice": "-", "threshold": None,
                             **_mean_std(v, METRICS)})
                continue
            per_thr = {t: _mean_std(g, METRICS) for t, g in v.groupby("profile_margin_threshold")}
            best = max(per_thr, key=lambda t: per_thr[t]["f1"])
            for choice, thr in (("default", DEFAULT_THRESHOLD), ("tuned", best)):
                if thr in per_thr:
                    rows.append({"dataset": dataset, "variant": variant, "choice": choice,
                                 "threshold": thr, **per_thr[thr]})
    return pd.DataFrame(rows)


def llm_pairs(df: pd.DataFrame) -> pd.DataFrame:
    # pollution_id makes sure both runs saw the identical polluted table
    key = SETTING + ["seed", "pollution_id"]
    l1 = df[df.variant == "profile_embed"].drop_duplicates(key, keep="last").set_index(key)
    l2 = df[df.variant == "compass"].drop_duplicates(key, keep="last").set_index(key)
    both = l1[["precision", "recall", "f1"]].join(l2[["precision", "f1"]], lsuffix="_l1", rsuffix="_llm",
                                                   how="inner")
    both["delta_f1"] = both["f1_llm"] - both["f1_l1"]
    both["f1_perfect"] = 2 * both["recall"] / (1 + both["recall"])
    both["headroom"] = both["f1_perfect"] - both["f1_llm"]
    cols = ["precision_l1", "f1_l1", "precision_llm", "f1_llm", "delta_f1", "f1_perfect", "headroom"]
    out = both.reset_index().groupby(SETTING).apply(lambda g: _mean_std(g, cols), include_groups=False)
    return out.reset_index().sort_values("precision_l1")


def llm_only(df: pd.DataFrame) -> pd.DataFrame:
    cols = ["precision", "recall", "f1", "llm_requests", "llm_total_tokens"]
    with_baseline = df[df.variant == "llm_only"].dataset.unique()
    rows = []
    for (dataset, rate), d in df[df.dataset.isin(with_baseline)].groupby(["dataset", "rate"]):
        v = d[d.variant == "llm_only"]
        rows.append({"dataset": dataset, "rate": rate, "method": "llm_only", "threshold": None,
                     **_mean_std(v, cols)})
        c = d[d.variant == "compass"]
        if c.empty:
            continue
        per_thr = {t: _mean_std(g, cols) for t, g in c.groupby("profile_margin_threshold")}
        best = max(per_thr, key=lambda t: per_thr[t]["f1"])
        for name, thr in (("compass_default", DEFAULT_THRESHOLD), ("compass_tuned", best)):
            if thr in per_thr:
                rows.append({"dataset": dataset, "rate": rate, "method": name, "threshold": thr,
                             **per_thr[thr]})
    return pd.DataFrame(rows)


def llm_volume(df: pd.DataFrame, rate: float, threshold: float) -> pd.DataFrame:
    d = df[(df.variant == "compass") & (df.rate == rate) & (df.profile_margin_threshold == threshold)]
    out = d.groupby("dataset").agg(
        n_seeds=("seed", "nunique"), cells=("n_cells", "first"),
        llm_requests=("llm_requests", "mean"), total_tokens=("llm_total_tokens", "mean"),
    )
    out["share_routed"] = out["llm_requests"] / out["cells"]
    return out.reset_index()


def _pollution(df: pd.DataFrame) -> pd.Series:
    return df["mechanisms"].map(lambda m: "swap-only" if m == "swap" else "mixed")


def srfn(df: pd.DataFrame) -> pd.DataFrame:
    """Best (tuned) setting of srFn and of COMPASS per dataset, rate and pollution."""
    df = df.assign(pollution=_pollution(df))
    rows = []
    groups = ["dataset", "rate", "pollution"]
    for key, g in df.groupby(groups):
        base = dict(zip(groups, key))
        for method, params in (("srfn", ["srfn_k", "srfn_min_gain"]),
                               ("compass", ["profile_margin_threshold"])):
            runs = g[g.variant == method]
            if runs.empty:
                continue
            per_setting = runs.groupby(params).apply(
                lambda s: _mean_std(s, METRICS), include_groups=False).reset_index()
            best = per_setting.loc[per_setting["f1"].idxmax()]
            setting = ", ".join(f"{p.replace('srfn_', '')}={best[p]:g}" for p in params)
            rows.append({**base, "method": method, "setting": setting, **best.drop(params).to_dict()})
    return pd.DataFrame(rows)


def main_comparison(df: pd.DataFrame) -> pd.DataFrame:
    rows = []
    for (dataset, rate), g in df.groupby(["dataset", "rate"]):
        c = g[g.variant == "compass"]
        by_thr = dict(list(c.groupby("profile_margin_threshold")))
        default = by_thr.get(DEFAULT_THRESHOLD, c.iloc[0:0])
        tuned = max(by_thr.values(), key=lambda v: v.f1.mean()) if by_thr else c.iloc[0:0]
        raha = g[g.variant == "raha"]
        s = g[g.variant == "srfn"]
        if len(s):
            best = s.groupby(["srfn_k", "srfn_min_gain"]).f1.mean().idxmax()
            s = s[(s.srfn_k == best[0]) & (s.srfn_min_gain == best[1])]
        llm = g[g.variant == "llm_only"]
        rows.append({
            "dataset": dataset, "rate": rate,
            "compass_f1": default.f1.mean(), "compass_f1_std": default.f1.std(ddof=1),
            "compass_f1_tuned": tuned.f1.mean(),
            "compass_tuned_threshold": tuned.profile_margin_threshold.iloc[0] if len(tuned) else None,
            "compass_src": default.source_column_accuracy.mean(),
            "compass_seeds": default.seed.nunique(),
            "layer1_f1": g[(g.variant == "profile_embed")
                           & (g.profile_margin_threshold == DEFAULT_THRESHOLD)].f1.mean(),
            "raha_f1": raha.f1.mean(), "raha_f1_std": raha.f1.std(ddof=1),
            "srfn_f1": s.f1.mean(), "srfn_src": s.source_column_accuracy.mean(),
            "srfn_setting": f"k={best[0]:g}, min_gain={best[1]:g}" if len(s) else None,
            "llm_only_f1": llm.f1.mean(), "llm_only_seeds": llm.seed.nunique(),
        })
    return pd.DataFrame(rows)


def llm_choice(df: pd.DataFrame, seed: int = 0, threshold: float = DEFAULT_THRESHOLD) -> pd.DataFrame:
    d = df[(df.seed == seed) & df.dataset.isin(df[df.variant == "compass_sol"].dataset)]
    rows = []
    for (dataset, rate), g in d.groupby(["dataset", "rate"]):
        at = g[g.profile_margin_threshold == threshold]

        def last(frame, variant):
            v = frame[frame.variant == variant]
            return v.iloc[-1] if len(v) else None

        l1, qwen, sol = last(at, "profile_embed"), last(at, "compass"), last(at, "compass_sol")
        lo_qwen, lo_sol = last(g, "llm_only"), last(g, "llm_only_sol")
        get = lambda run, col: run[col] if run is not None else None
        rows.append({
            "dataset": dataset, "rate": rate,
            "layer1_f1": get(l1, "f1"),
            "ceiling_f1": 2 * l1.recall / (1 + l1.recall) if l1 is not None else None,
            "qwen_f1": get(qwen, "f1"), "sol_f1": get(sol, "f1"),
            "qwen_src": get(qwen, "source_column_accuracy"),
            "sol_src": get(sol, "source_column_accuracy"),
            "sol_requests": get(sol, "llm_requests"),
            "llm_only_qwen_f1": get(lo_qwen, "f1"), "llm_only_sol_f1": get(lo_sol, "f1"),
            "llm_only_sol_rows": get(lo_sol, "eval_row_fraction"),
            "llm_only_sol_requests": get(lo_sol, "llm_requests"),
        })
    return pd.DataFrame(rows)


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--results", default="experiments/results.csv")
    ap.add_argument("--out", default=None, help="Folder for the CSVs; otherwise only printed.")
    ap.add_argument("--rate", type=float, default=0.01, help="Rate of the ablation table.")
    ap.add_argument("--volume-rate", type=float, default=0.05)
    ap.add_argument("--volume-threshold", type=float, default=-1.5)
    args = ap.parse_args()

    df = load(args.results)
    mixed = df[df.mechanisms == MIXED]
    tables = {
        "ablation": ablation(mixed, args.rate),
        "llm_pairs": llm_pairs(mixed),
        "llm_volume": llm_volume(mixed, args.volume_rate, args.volume_threshold),
        "llm_only": llm_only(mixed),
        "srfn": srfn(df),
        "main_comparison": main_comparison(mixed),
        "llm_choice": llm_choice(mixed),
    }
    for name, table in tables.items():
        print(f"\n== {name}\n{table.round(3).to_string(index=False)}")
        if args.out:
            Path(args.out).mkdir(parents=True, exist_ok=True)
            table.to_csv(Path(args.out) / f"{name}.csv", index=False)


if __name__ == "__main__":
    main()
