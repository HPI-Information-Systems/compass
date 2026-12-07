"""Injects misfielded values (insertion, swap, shift) and logs every corrupted cell.

- `rate` is the fraction of all cells, split evenly over the mechanisms; a cell is
  corrupted at most once.
- Rows and column pairs are drawn uniformly at random, not by similarity, which
  would favour embedding-based detectors.
- Source values come from the original row, so corruptions never chain.
- Shift moves the values of `shift_width` neighbouring columns by `shift_offset`
  without wraparound, so it corrupts `shift_width - shift_offset` cells.
"""

from __future__ import annotations

import warnings
from dataclasses import dataclass

import numpy as np
import pandas as pd

from benchmark.config import PollutionConfig

MECHANISMS = ("insertion", "swap", "shift")

LOG_COLUMNS = [
    "row_index",
    "column_name",
    "original_value",
    "polluted_value",
    "source_column",
    "mechanism",
    "strategy",
    "seed",
]


@dataclass
class _Combo:
    mechanism: str
    strategy: str
    budget: int


def pollute(df: pd.DataFrame, config: PollutionConfig, seed: int) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Returns (polluted copy of `df`, corruption log)."""

    rng = np.random.default_rng(seed)
    polluted = df.copy().astype(object)
    n_rows, n_cols = df.shape
    if n_cols < 2:
        raise ValueError("pollute() requires at least two columns.")

    total_budget = round(config.rate * n_rows * n_cols)
    combos = _build_combos(config, total_budget)

    corrupted_cells: set[tuple[int, str]] = set()
    log_rows: list[dict] = []

    for combo in combos:
        _run_combo(
            combo=combo,
            df=df,
            polluted=polluted,
            rng=rng,
            corrupted_cells=corrupted_cells,
            log_rows=log_rows,
            shift_width=config.shift_width,
            shift_offset=config.shift_offset,
            seed=seed,
        )

    log_df = pd.DataFrame(log_rows, columns=LOG_COLUMNS)
    return polluted, log_df


def _build_combos(config: PollutionConfig, total_budget: int) -> list[_Combo]:
    for mechanism in config.mechanisms:
        if mechanism not in MECHANISMS:
            raise ValueError(f"Unknown mechanism '{mechanism}'.")
    if not config.mechanisms:
        return []
    # shift windows are contiguous, so no pair selection applies
    strategies = ["uniform" if m == "shift" else "random" for m in config.mechanisms]
    n = len(config.mechanisms)
    budgets = [total_budget // n] * n
    # rounding remainder goes to the first mechanisms, so the budget is exact
    for i in range(total_budget - sum(budgets)):
        budgets[i] += 1
    return [_Combo(m, st, b) for m, st, b in zip(config.mechanisms, strategies, budgets)]


def _run_combo(
    combo: _Combo,
    df: pd.DataFrame,
    polluted: pd.DataFrame,
    rng: np.random.Generator,
    corrupted_cells: set[tuple[int, str]],
    log_rows: list[dict],
    shift_width: int,
    shift_offset: int,
    seed: int,
) -> None:
    if combo.budget <= 0:
        return

    columns = list(df.columns)
    n_rows = len(df)
    consumed = 0
    max_attempts = combo.budget * 50 + 200
    attempts = 0

    while consumed < combo.budget and attempts < max_attempts:
        attempts += 1
        row_index = int(rng.integers(0, n_rows))

        if combo.mechanism == "insertion":
            source_col, target_col = _pick_pair(columns, rng)
            if (row_index, target_col) in corrupted_cells:
                continue
            source_value = df.at[row_index, source_col]
            if pd.isna(source_value):
                continue
            original_value = df.at[row_index, target_col]
            polluted.at[row_index, target_col] = source_value
            corrupted_cells.add((row_index, target_col))
            log_rows.append(
                _make_log_row(row_index, target_col, original_value, source_value, source_col, combo, seed)
            )
            consumed += 1

        elif combo.mechanism == "swap":
            col_a, col_b = _pick_pair(columns, rng)
            if (row_index, col_a) in corrupted_cells or (row_index, col_b) in corrupted_cells:
                continue
            value_a = df.at[row_index, col_a]
            value_b = df.at[row_index, col_b]
            if pd.isna(value_a) or pd.isna(value_b):
                continue
            polluted.at[row_index, col_a] = value_b
            polluted.at[row_index, col_b] = value_a
            corrupted_cells.add((row_index, col_a))
            corrupted_cells.add((row_index, col_b))
            log_rows.append(_make_log_row(row_index, col_a, value_a, value_b, col_b, combo, seed))
            log_rows.append(_make_log_row(row_index, col_b, value_b, value_a, col_a, combo, seed))
            consumed += 2

        elif combo.mechanism == "shift":
            window = _pick_shift_window(columns, rng, shift_width)
            # the first shift_offset columns have no in-window source and stay untouched
            targets = window[shift_offset:]
            sources = window[: len(window) - shift_offset]
            if any((row_index, col) in corrupted_cells for col in targets):
                continue
            source_values = [df.at[row_index, col] for col in sources]
            if any(pd.isna(v) for v in source_values):
                continue
            original_values = [df.at[row_index, col] for col in targets]
            for col, new_value, original_value, source_col in zip(
                targets, source_values, original_values, sources
            ):
                polluted.at[row_index, col] = new_value
                corrupted_cells.add((row_index, col))
                log_rows.append(
                    _make_log_row(row_index, col, original_value, new_value, source_col, combo, seed)
                )
            consumed += len(targets)

    if consumed < combo.budget:
        warnings.warn(
            f"({combo.mechanism}, {combo.strategy}): only injected {consumed}/{combo.budget} "
            "cells before exhausting attempts (likely too few eligible non-null cells/pairs).",
            stacklevel=2,
        )


def _make_log_row(row_index, column_name, original_value, polluted_value, source_column, combo, seed) -> dict:
    return {
        "row_index": row_index,
        "column_name": column_name,
        "original_value": original_value,
        "polluted_value": polluted_value,
        "source_column": source_column,
        "mechanism": combo.mechanism,
        "strategy": combo.strategy,
        "seed": seed,
    }


def _pick_pair(columns: list[str], rng: np.random.Generator) -> tuple[str, str]:
    a, b = rng.choice(len(columns), size=2, replace=False)
    return columns[a], columns[b]


def _pick_shift_window(columns: list[str], rng: np.random.Generator, shift_width: int) -> list[str]:
    width = min(shift_width, len(columns))
    start = int(rng.integers(0, len(columns) - width + 1))
    return columns[start : start + width]
