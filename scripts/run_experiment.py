#!/usr/bin/env python
"""Runs one YAML config: pollutes (or reuses the cached pollution), runs the detectors
and the `sweep:` variants, scores them and appends one row per run to
experiments/results.csv. Runs with more than 5% failed LLM requests get `valid=False`.

    python scripts/run_experiment.py experiments/config.yaml --notes "grid v1"
"""

from __future__ import annotations

import argparse
import copy
import time
from dataclasses import asdict, replace
from pathlib import Path

import pandas as pd
import yaml

import benchmark.config as benchmark_config
import detection.config as detection_config
from benchmark.datasets.registry import load_dataset
from benchmark.pipeline import generate_benchmark
from detection.run import run_detection
from evaluation.pipeline import run_evaluation

from experiments.results_tracking import (
    RESULTS_PATH,
    find_polluted,
    log_run,
    make_run_id,
    polluted_dir,
    pollution_id,
)

RUNS_DIR = Path("experiments/runs")
MAX_LLM_FAILURE_RATE = 0.05
_ROW_FRACTION = 1.0  # the config's eval_row_fraction, logged on every row

# compass fields a sweep variant is allowed to override.
_SWEEPABLE = {
    "use_profile", "use_embedding", "use_llm",
    "profile_margin_threshold", "embed_margin_threshold",
    "top_k",
}


def _load_raw(config_path: str) -> dict:
    with open(config_path) as fh:
        return yaml.safe_load(fh) or {}


def _compass_params(ca) -> dict:
    return {
        "use_profile": ca.use_profile,
        "use_embedding": ca.use_embedding,
        "use_llm": ca.use_llm,
        "profile_margin_threshold": ca.profile_margin_threshold,
        "embed_margin_threshold": ca.embed_margin_threshold,
        "top_k": ca.top_k,
        "llm_model": ca.llm_model,
        "llm_remote_model": ca.llm_remote_model,
        "llm_max_concurrency": ca.llm_max_concurrency,
        "llm_temperature": ca.llm_temperature,
        "llm_api": ca.llm_api,
        "llm_reasoning_effort": ca.llm_reasoning_effort,
        "llm_prompt": ca.llm_prompt,
        "margins_row_fraction": ca.margins_row_fraction,
    }


def _clean_metrics(overall_df) -> dict:
    m = overall_df.iloc[0].to_dict()
    for k in ("dataset", "detector", "pollution_level"):
        m.pop(k, None)
    return m


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("config", help="Single YAML with dataset, pollution, detection, and optional sweep sections.")
    parser.add_argument("--notes", default="", help="Free-text note recorded on every row of this run.")
    parser.add_argument("--force-regenerate", action="store_true",
                        help="Re-pollute even if a cached folder for this config exists.")
    parser.add_argument("--seeds", type=int, nargs="+", default=None,
                        help="Override the config's seeds, e.g. to split a config over several jobs.")
    parser.add_argument("--skip-done", action="store_true",
                        help="Skip runs already in results.csv (same pollution, variant and threshold).")
    parser.add_argument("--pollute-only", action="store_true",
                        help="Only create the cached pollution (run once before parallel jobs).")
    args = parser.parse_args()

    bench_config = benchmark_config.load_config(args.config)
    det_config = detection_config.load_config(args.config)
    raw = _load_raw(args.config)
    sweep = raw.get("sweep") or []
    save_margins = raw.get("save_margins", True)
    global _ROW_FRACTION
    _ROW_FRACTION = raw.get("eval_row_fraction", 1.0)
    # `seeds: [0, 1, 2]` repeats everything per seed (pollution, embedding sample, raha)
    seeds = args.seeds or raw.get("seeds") or [bench_config.seed]
    global _DONE
    _DONE = _done_runs() if args.skip_done else set()

    RUNS_DIR.mkdir(parents=True, exist_ok=True)
    clean_df = load_dataset(bench_config.dataset) if "raha" in det_config.detectors else None

    for seed in seeds:
        b_cfg = replace(bench_config, seed=seed)
        d_cfg = replace(det_config, seed=seed)
        pid, polluted_df, log_df = _get_pollution(b_cfg, args.force_regenerate)
        if args.pollute_only:
            continue
        if _ROW_FRACTION < 1.0:
            polluted_df = polluted_df.sample(frac=_ROW_FRACTION, random_state=seed).sort_index()
            log_df = log_df[log_df.row_index.isin(polluted_df.index)]
        if sweep:
            _run_sweep(sweep, d_cfg, b_cfg, polluted_df, log_df, clean_df, pid,
                       args.notes, save_margins)
        elif "compass" in d_cfg.detectors:
            _run_one_detector("compass", d_cfg, b_cfg, polluted_df, log_df,
                              clean_df, pid, args.notes, "compass", save_margins)
        if "raha" in d_cfg.detectors:
            _run_one_detector("raha", d_cfg, b_cfg, polluted_df, log_df,
                              clean_df, pid, args.notes, "raha", save_margins)
        if "srfn" in d_cfg.detectors:
            # `srfn_sweep: [{k: 3, min_gain: 0.1}, ...]` runs srfn once per entry
            for entry in raw.get("srfn_sweep") or [{}]:
                s_cfg = replace(d_cfg, srfn=replace(d_cfg.srfn, **entry))
                _run_one_detector("srfn", s_cfg, b_cfg, polluted_df, log_df,
                                  clean_df, pid, args.notes, "srfn", save_margins)


_DONE: set = set()


def _run_key(pid, variant, det_config) -> tuple:
    if variant == "srfn":
        s = det_config.srfn
        return (pid, variant, (s.k, s.n_reference, float(s.min_gain)))
    thr = None if variant == "raha" else float(det_config.compass.profile_margin_threshold)
    return (pid, variant, thr)


def _done_runs() -> set:
    if not RESULTS_PATH.exists():
        return set()
    df = pd.read_csv(RESULTS_PATH)
    df = df[df["valid"].astype(str) == "True"] if "valid" in df else df
    done = set()
    for r in df.itertuples():
        if r.variant == "srfn":
            thr = (int(r.srfn_k), int(r.srfn_n_reference), float(r.srfn_min_gain))
        else:
            thr = None if r.variant == "raha" else float(r.profile_margin_threshold)
        done.add((r.pollution_id, r.variant, thr))
    return done


def _get_pollution(bench_config, force_regenerate: bool):
    """Reuse the cached pollution for this config (content hash), else generate it."""

    pid = pollution_id(bench_config.dataset, bench_config.seed, bench_config.pollution)
    cached = None if force_regenerate else find_polluted(pid)
    if cached is not None:
        print(f"[pollution] reusing {pid}")
        return pid, pd.read_csv(cached / "polluted.csv"), pd.read_csv(cached / "pollution_log.csv")

    result = generate_benchmark(bench_config)
    polluted_df, log_df = result["polluted"], result["pollution_log"]
    out = polluted_dir(pid)
    out.mkdir(parents=True, exist_ok=True)
    polluted_df.to_csv(out / "polluted.csv", index=False)
    log_df.to_csv(out / "pollution_log.csv", index=False)
    # resolved config (single seed) that reproduces this folder
    snapshot = {"dataset": bench_config.dataset, "seed": bench_config.seed,
                "pollution": asdict(bench_config.pollution)}
    with open(out / "config.yaml", "w") as fh:
        yaml.safe_dump(snapshot, fh, sort_keys=False)
    print(f"[pollution] generated {pid} ({len(polluted_df)} rows, {len(log_df)} corrupted cells)")
    return pid, polluted_df, log_df


def _run_sweep(sweep, det_config, bench_config, polluted_df, log_df, clean_df, pid, notes,
               save_margins):
    for entry in sweep:
        entry = dict(entry)
        variant = entry.pop("name", None) or _auto_variant_name(entry)
        overrides = {k: v for k, v in entry.items() if k in _SWEEPABLE}
        unknown = set(entry) - _SWEEPABLE
        if unknown:
            print(f"[sweep:{variant}] ignoring unknown fields: {sorted(unknown)}")

        ca = replace(det_config.compass, **overrides)
        variant_config = copy.copy(det_config)
        variant_config.compass = ca
        variant_config.detectors = ["compass"]

        _run_one_detector("compass", variant_config, bench_config, polluted_df,
                          log_df, clean_df, pid, notes, variant, save_margins)


def _drop_empty_cells(pred_df: pd.DataFrame, polluted_df: pd.DataFrame) -> pd.DataFrame:
    if pred_df.empty:
        return pred_df
    empty = polluted_df.isna()
    return pred_df[[not empty.at[r, c] for r, c in zip(pred_df["row_index"], pred_df["column_name"])]]


def _run_one_detector(detector_name, det_config, bench_config, polluted_df, log_df,
                      clean_df, pid, notes, variant, save_margins):
    single = copy.copy(det_config)
    single.detectors = [detector_name]

    if _run_key(pid, variant, det_config) in _DONE:
        print(f"[skip] {variant} on {pid} already in results.csv")
        return

    run_id = make_run_id()
    pred_path = RUNS_DIR / f"{run_id}.csv"
    margins_path = (
        RUNS_DIR / f"{run_id}_margins.csv"
        if detector_name == "compass" and save_margins
        else None
    )

    # filled by run_detection from the detector's last_stats (raha has none -> zeros)
    stats = {}
    t0 = time.perf_counter()
    preds = run_detection(
        polluted_df, single, clean_df=clean_df,
        margins_path=margins_path, stats=stats,
    )
    total_wall_seconds = time.perf_counter() - t0
    # an empty cell cannot be misfielded, so no detector may flag it (Raha and srFn can)
    pred_df = _drop_empty_cells(preds[detector_name], polluted_df)

    results = run_evaluation(
        {detector_name: pred_df}, log_df,
        dataset=bench_config.dataset,
        pollution_level=bench_config.pollution.rate,
    )
    metrics = _clean_metrics(results["overall"])

    detector_stats = stats.get(detector_name, {})
    metrics["total_wall_seconds"] = total_wall_seconds
    metrics["llm_wall_seconds"] = detector_stats.get("llm_seconds", 0.0)
    metrics["llm_requests"] = detector_stats.get("llm_requests", 0)
    metrics["llm_failed_requests"] = detector_stats.get("llm_failed_requests", 0)
    metrics["llm_failure_rate"] = (
        metrics["llm_failed_requests"] / metrics["llm_requests"]
        if metrics["llm_requests"] else 0.0
    )
    # runs that lost too many LLM requests mostly show Layer 1; exclude them from LLM results
    metrics["valid"] = metrics["llm_failure_rate"] <= MAX_LLM_FAILURE_RATE
    metrics["llm_failures_by_reason"] = str(detector_stats.get("llm_failures_by_reason", {}))
    metrics["llm_prompt_tokens"] = detector_stats.get("llm_prompt_tokens", 0)
    metrics["llm_completion_tokens"] = detector_stats.get("llm_completion_tokens", 0)
    metrics["llm_total_tokens"] = detector_stats.get("llm_total_tokens", 0)
    metrics["n_cells"] = detector_stats.get("n_cells", 0)

    if detector_name == "compass":
        params = _compass_params(det_config.compass)
    elif detector_name == "raha":
        params = {"raha_labeling_budget": det_config.raha.labeling_budget,
                  "raha_algorithms": ",".join(det_config.raha.algorithms)}
    elif detector_name == "srfn":
        params = {f"srfn_{k}": v for k, v in asdict(det_config.srfn).items()}
    else:
        params = {}
    params["variant"] = variant
    params["eval_row_fraction"] = _ROW_FRACTION
    params["margins_path"] = str(margins_path) if margins_path else ""

    pred_df.to_csv(pred_path, index=False)
    log_run(
        run_id=run_id,
        pid=pid,
        dataset=bench_config.dataset,
        seed=bench_config.seed,
        pollution_config=bench_config.pollution,
        detector=detector_name,
        detector_params=params,
        metrics=metrics,
        predictions_path=str(pred_path),
        notes=notes,
    )
    failed_note = (
        f", llm_failed={metrics['llm_failed_requests']} ({metrics['llm_failure_rate']:.0%})"
        if metrics["llm_failed_requests"] else ""
    )
    if not metrics["valid"]:
        print(f"[{run_id}] WARNING: {metrics['llm_failure_rate']:.0%} of LLM requests failed, "
              f"row marked valid=False")
    print(f"[{run_id}] {variant} ({detector_name}): f1={metrics.get('f1')}, "
          f"llm_requests={metrics['llm_requests']}{failed_note}, wall={total_wall_seconds:.1f}s")


def _auto_variant_name(entry: dict) -> str:
    parts = []
    if entry.get("use_profile"):
        parts.append("profile")
    if entry.get("use_embedding"):
        parts.append("embed")
    if entry.get("use_llm"):
        parts.append("llm")
    return "+".join(parts) if parts else "variant"


if __name__ == "__main__":
    main()