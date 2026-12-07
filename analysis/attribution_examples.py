#!/usr/bin/env python3
"""Attribution, detection errors, LLM effect and example cells (Sections 6.2 and 6.3).

Pairs Layer 1 (`profile_embed`) with full COMPASS (`compass`) for every seed of one
setting on mixed pollution and sums over seeds: source-column accuracy (split by
whether the source column has a same-type sibling), frequent wrong attributions and
false positives, correct and wrong vetoes, fixed and broken source columns.

    python -m analysis.attribution_examples --dataset movies_1 --rate 0.01 --threshold -2.5
"""

from __future__ import annotations

import argparse
import re
from pathlib import Path

import pandas as pd

MIXED = "insertion,swap,shift"
KEY = ["pollution_id", "variant", "profile_margin_threshold", "srfn_k", "srfn_min_gain"]
CELL = ["row_index", "column_name"]

# coarse column types (numeric, datetime, list, short_text, long_text), independent of the detector's own features
TIME_RE = re.compile(
    r"^\s*\d{1,2}[:.]\d{2}\s*(a\.?m\.?|p\.?m\.?)?\s*$", re.IGNORECASE
)
DATE_RE = re.compile(r"^\s*\d{4}-\d{2}-\d{2}|^\s*\d{1,2}/\d{1,2}/\d{2,4}")


def is_numeric(value):
    try:
        float(str(value).replace(",", ""))
        return True
    except (TypeError, ValueError):
        return False


def tag_value(value):
    text = str(value).strip()
    if text == "" or text.lower() in {"nan", "none", "null"}:
        return None
    if TIME_RE.match(text) or DATE_RE.match(text):
        return "datetime"
    if is_numeric(text):
        return "numeric"
    if "," in text and len(text.split(",")) >= 3:
        return "list"
    if len(text.split()) > 8:
        return "long_text"
    return "short_text"


def column_types(table, sample=400):
    """Assign one coarse type tag per column by majority vote over a sample."""
    types = {}
    for column in table.columns:
        tags = [tag_value(v) for v in table[column].head(sample)]
        tags = [t for t in tags if t is not None]
        types[column] = pd.Series(tags).mode().iat[0] if tags else "short_text"
    return types


def load_runs(results: str, dataset: str, rate: float, threshold: float) -> pd.DataFrame:
    df = pd.read_csv(results)
    df = df[df["valid"].astype(str) == "True"]
    df = df.drop_duplicates([k for k in KEY if k in df], keep="last")
    df = df[(df.dataset == dataset) & (df.rate == rate) & (df.mechanisms == MIXED)
            & (df.profile_margin_threshold == threshold)
            & df.variant.isin(["profile_embed", "compass"])]
    pairs = df.pivot_table(index=["seed", "pollution_id"], columns="variant",
                           values="predictions_path", aggfunc="last").dropna().reset_index()
    if pairs.empty:
        raise SystemExit("No seed has both a profile_embed and a compass run for this setting.")
    return pairs.sort_values("seed")


def short(value, width: int = 40) -> str:
    text = str(value)
    return text if len(text) <= width else text[: width - 3] + "..."


def show_example(kind: str, cell: tuple, table: pd.DataFrame, log: pd.DataFrame,
                 l1: pd.DataFrame, l2: pd.DataFrame) -> None:
    row, col = cell
    truth = log.set_index(CELL)
    src_true = truth.loc[cell, "source_column"] if cell in truth.index else "- (clean cell)"
    s1 = l1.set_index(CELL)["source_column"].get(cell, "-")
    s2 = l2.set_index(CELL)["source_column"].get(cell, "- (not flagged)")
    tup = ", ".join(f"{c}={short(v, 25)}" for c, v in table.loc[row].items())
    print(f"  [{kind}] row {row}, column {col!r}, value {short(table.at[row, col])!r}")
    print(f"      true source: {src_true} | Layer-1 source: {s1} | COMPASS source: {s2}")
    print(f"      tuple: {tup}")


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--results", default="experiments/results.csv")
    ap.add_argument("--polluted-root", default="data/polluted")
    ap.add_argument("--clean-root", default="data/clean")
    ap.add_argument("--dataset", required=True)
    ap.add_argument("--rate", type=float, required=True)
    ap.add_argument("--threshold", type=float, required=True)
    ap.add_argument("--n", type=int, default=3, help="examples per category")
    args = ap.parse_args()

    pairs = load_runs(args.results, args.dataset, args.rate, args.threshold)
    clean = pd.read_csv(Path(args.clean_root) / args.dataset / "clean.csv")
    types = column_types(clean)
    tag_counts = pd.Series(types).value_counts()
    has_sibling = {c: tag_counts[t] > 1 for c, t in types.items()}

    tps, fps, effect = [], [], {k: 0 for k in
                                ("flagged_l1", "correct_veto", "wrong_veto", "fixed_source", "broken_source")}
    examples = None
    for _, p in pairs.iterrows():
        root = Path(args.polluted_root) / p["pollution_id"]
        log = pd.read_csv(root / "pollution_log.csv")
        l1 = pd.read_csv(p["profile_embed"])
        l2 = pd.read_csv(p["compass"])
        truth = set(zip(log.row_index, log.column_name))
        true_src = log.set_index(CELL)["source_column"]
        src1 = l1.set_index(CELL)["source_column"]
        src2 = l2.set_index(CELL)["source_column"]
        f1, f2 = set(src1.index), set(src2.index)

        # 1-2: attribution on true positives, detection errors on false positives
        tp = l2.merge(log[CELL + ["source_column"]], on=CELL, suffixes=("_pred", "_true"))
        tp["pollution_id"] = p["pollution_id"]
        tps.append(tp)
        fps.append(l2[[c not in truth for c in zip(l2.row_index, l2.column_name)]])

        # 3: what the LLM changed
        vetoed = f1 - f2
        cats = {
            "correct veto": sorted(vetoed - truth),
            "wrong veto": sorted(vetoed & truth),
            "fixed source": sorted(c for c in f1 & f2 & truth
                                   if src1[c] != true_src[c] and src2[c] == true_src[c]),
            "broken source": sorted(c for c in f1 & f2 & truth
                                    if src1[c] == true_src[c] and src2[c] != true_src[c]),
        }
        effect["flagged_l1"] += len(f1)
        for k, v in cats.items():
            effect[k.replace(" ", "_")] += len(v)
        if examples is None:  # examples from the first seed only
            examples = (p, cats, pd.read_csv(root / "polluted.csv"), log, l1, l2)

    tp = pd.concat(tps)
    tp["correct"] = tp.source_column_pred.astype(str) == tp.source_column_true.astype(str)
    tp["sibling"] = tp.source_column_true.map(has_sibling)
    n_seeds = len(pairs)
    print(f"{args.dataset}, rate {args.rate}, threshold {args.threshold}: "
          f"{n_seeds} seed(s) {sorted(pairs.seed.tolist())}, counts summed over seeds\n")

    print("1. Attribution (full COMPASS, true positives)")
    print(f"   source-column accuracy {tp.correct.mean():.3f} (n={len(tp)})")
    for flag, g in tp.groupby("sibling"):
        label = "source has a same-type sibling" if flag else "source type is unique"
        print(f"   {label:32s} {g.correct.mean():.3f} (n={len(g)})")
    wrong = tp[~tp.correct]
    if len(wrong):
        same = [types.get(a) == types.get(b) for a, b in zip(wrong.source_column_pred, wrong.source_column_true)]
        print(f"   {len(wrong)} wrong attributions, {sum(same) / len(same):.0%} to a column of the same type")
        print("   most frequent (true source -> predicted source):")
        top = wrong.groupby(["source_column_true", "source_column_pred"]).size().nlargest(8)
        for (a, b), n in top.items():
            print(f"     {a} -> {b}: {n}")

    print("\n2. Detection errors (full COMPASS, false positives)")
    fp = pd.concat(fps)
    print(f"   {len(fp)} false positives; most frequent (flagged column <- proposed source):")
    for (a, b), n in fp.groupby(["column_name", "source_column"]).size().nlargest(8).items():
        print(f"     {a} <- {b}: {n}")

    print("\n3. LLM effect (Layer 1 -> full COMPASS)")
    print(f"   Layer-1 flags: {effect['flagged_l1']}")
    for k in ("correct_veto", "wrong_veto", "fixed_source", "broken_source"):
        print(f"   {k.replace('_', ' '):14s} {effect[k]}")

    p, cats, table, log, l1, l2 = examples
    print(f"\n4. Examples (seed {p['seed']}, pollution {p['pollution_id']})")
    for kind, cells in cats.items():
        for cell in cells[: args.n]:
            show_example(kind, cell, table, log, l1, l2)
    first = tp[(tp.pollution_id == p["pollution_id"]) & ~tp.correct]
    for cell in [tuple(c) for c in first[CELL].head(args.n).values]:
        show_example("wrong attribution", cell, table, log, l1, l2)


if __name__ == "__main__":
    main()
