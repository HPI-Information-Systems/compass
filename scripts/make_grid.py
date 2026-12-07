#!/usr/bin/env python
"""Writes the paper's experiment configs (never overwrites a file).

- `final`: every dataset, rate and threshold on mixed pollution (Weather + LLM: seed 0)
- `srfn`: srFn on the same pollution, and COMPASS and srFn on swap-only pollution
- `llm_only`: every cell to the LLM with a neutral prompt (Flights, Movies)
- `openai`, `sol_movies_sample`: GPT-6.2 Sol runs (seed 0; needs OPENAI_API_KEY)

    python scripts/make_grid.py --grid final --out experiments/configs/final
"""

from __future__ import annotations

import argparse
from pathlib import Path

import yaml

DATASETS = ["movies_1", "flights", "australian_weather"]
RATES = [0.01, 0.02, 0.05]
THRESHOLDS = [-2.5, -1.5]
SEEDS = [0, 1, 2]
# threshold-free detectors (Raha, srFn) run only in the default threshold's configs
DEFAULT_THRESHOLD = -2.5
LARGE = {"australian_weather"}  # margins sampled; LLM only for seed 0

LAYER1 = [
    {"name": "profile_only", "use_profile": True, "use_embedding": False, "use_llm": False},
    {"name": "embed_only", "use_profile": False, "use_embedding": True, "use_llm": False},
    {"name": "profile_embed", "use_profile": True, "use_embedding": True, "use_llm": False},
]
LLM = {"name": "compass", "use_profile": True, "use_embedding": True, "use_llm": True}
MIXED = ["insertion", "swap", "shift"]

# srFn has no threshold; its "significantly better" rule (min_gain) and k form its grid
SRFN_GRID = [{"k": k, "min_gain": g} for k in (3, 5, 10) for g in (0.0, 0.1, 0.2)]
SRFN_GRID_LARGE = [{"k": 5, "min_gain": g} for g in (0.0, 0.1, 0.2)]  # Weather: 3-4 h per run


def build(dataset, rate, threshold, seeds, sweep, detectors, llm_base_url, mechanisms=MIXED):
    cfg = {
        "dataset": dataset,
        "seeds": seeds,
        "pollution": {
            "rate": rate,
            "mechanisms": mechanisms,
            "shift_width": 3,
            "shift_offset": 1,
        },
        "embeddings": {"model": "all-MiniLM-L6-v2", "device": None, "embedding_value_sample": 20},
        "compass": {
            "profile_margin_threshold": threshold,
            "embed_margin_threshold": threshold,
            "top_k": 3,
            "llm_model": "Qwen/Qwen3.6-27B",
            "llm_remote_model": "detector-llm",
            "llm_base_url": llm_base_url,
            "llm_max_concurrency": 8,
            "llm_temperature": 0.0,
            "margins_row_fraction": 0.1 if dataset in LARGE else 1.0,
        },
        "raha": {"labeling_budget": 20, "algorithms": ["PVD", "RVD", "OD"]},
        "detectors": detectors,
        "srfn": {"n_reference": 1000},
        "save_margins": True,
        "sweep": sweep,
    }
    if "srfn" in detectors:
        cfg["srfn_sweep"] = SRFN_GRID_LARGE if dataset in LARGE else SRFN_GRID
    return cfg


def _tag(dataset, rate, thr=None):
    tag = f"{dataset}_rate{int(rate * 100):02d}"
    return tag if thr is None else tag + f"_thr{abs(thr):.1f}".replace(".", "")


def final_grid(url) -> dict:
    configs = {}
    for dataset in DATASETS:
        for rate in RATES:
            for thr in THRESHOLDS:
                tag = _tag(dataset, rate, thr)
                detectors = ["compass"] + (["raha"] if thr == DEFAULT_THRESHOLD else [])
                if dataset in LARGE:
                    configs[tag] = build(dataset, rate, thr, SEEDS, LAYER1, detectors, url)
                    configs[tag + "_llm"] = build(dataset, rate, thr, [0], [LLM], ["compass"], url)
                else:
                    configs[tag] = build(dataset, rate, thr, SEEDS, LAYER1 + [LLM], detectors, url)
    return configs


def srfn_grid(url) -> dict:
    configs = {}
    for dataset in DATASETS:
        for rate in RATES:
            # same pollution as the final grid, so srFn compares to COMPASS on identical data
            configs["srfn_mixed_" + _tag(dataset, rate)] = build(
                dataset, rate, DEFAULT_THRESHOLD, SEEDS, [], ["srfn"], url)
            configs["swap_srfn_" + _tag(dataset, rate)] = build(
                dataset, rate, DEFAULT_THRESHOLD, SEEDS, [], ["srfn"], url, mechanisms=["swap"])
            for thr in THRESHOLDS:
                sweep = LAYER1 if dataset in LARGE else LAYER1 + [LLM]
                configs["swap_" + _tag(dataset, rate, thr)] = build(
                    dataset, rate, thr, SEEDS, sweep, ["compass"], url, mechanisms=["swap"])
    return configs


LLM_ONLY = {"name": "llm_only", "use_profile": True, "use_embedding": True, "use_llm": True}
ALL_COLUMNS = 99  # top_k above any column count: every column is an option
FLAG_ALL = 999.0  # above every z-scored margin, so Layer 1 flags every cell


def llm_only_grid(url) -> dict:
    configs = {}
    for dataset, seeds in (("flights", SEEDS), ("movies_1", [0])):
        for rate in RATES:
            cfg = build(dataset, rate, FLAG_ALL, seeds, [LLM_ONLY], ["compass"], url)
            cfg["save_margins"] = False
            cfg["compass"].update(top_k=ALL_COLUMNS, llm_prompt="neutral")
            configs["llm_only_" + _tag(dataset, rate)] = cfg
    return configs


SOL = {"llm_api": "openai", "llm_model": "gpt-6.2-sol", "llm_remote_model": "gpt-6.2-sol",
       "llm_base_url": "https://api.openai.com/v1", "llm_reasoning_effort": "low",
       "llm_temperature": None,  # Sol rejects temperature 0; the default (1) is used
       "llm_max_concurrency": 16}


def openai_grid(url) -> dict:
    configs = {}
    for dataset in ("flights", "movies_1"):
        for rate in RATES:
            cfg = build(dataset, rate, DEFAULT_THRESHOLD, [0], [dict(LLM, name="compass_sol")],
                        ["compass"], url)
            cfg["save_margins"] = False
            cfg["compass"].update(SOL)
            configs["sol_" + _tag(dataset, rate, DEFAULT_THRESHOLD)] = cfg
    for cfg_tag, cfg in llm_only_grid(url).items():
        if cfg["dataset"] == "flights":
            cfg["seeds"] = [0]
            cfg["sweep"] = [dict(LLM_ONLY, name="llm_only_sol")]
            cfg["compass"].update(SOL)
            configs["sol_" + cfg_tag] = cfg
    return configs


def sol_movies_sample_grid(url) -> dict:
    configs = {}
    for tag, cfg in llm_only_grid(url).items():
        if cfg["dataset"] == "movies_1":
            cfg["sweep"] = [dict(LLM_ONLY, name="llm_only_sol")]
            cfg["compass"].update(SOL)
            cfg["eval_row_fraction"] = 0.1
            configs["sol_sample10_" + tag] = cfg
    return configs


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--grid", choices=["final", "srfn", "llm_only", "openai", "sol_movies_sample"], default="final")
    ap.add_argument("--out", required=True)
    # written by scripts/serve_vllm.sbatch, read before every LLM batch
    ap.add_argument("--llm-base-url", default="file:experiments/vllm_endpoint")
    args = ap.parse_args()

    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    grids = {"final": final_grid, "srfn": srfn_grid, "llm_only": llm_only_grid, "openai": openai_grid,
             "sol_movies_sample": sol_movies_sample_grid}
    configs = grids[args.grid](args.llm_base_url)

    for tag, cfg in configs.items():
        path = out / f"{tag}.yaml"
        if path.exists():
            raise FileExistsError(f"{path} exists; configs are immutable, use a new --out folder.")
        with open(path, "w") as fh:
            fh.write("# generated by scripts/make_grid.py, do not edit\n")
            yaml.safe_dump(cfg, fh, sort_keys=False)
    print(f"wrote {len(configs)} configs to {out}/")


if __name__ == "__main__":
    main()
