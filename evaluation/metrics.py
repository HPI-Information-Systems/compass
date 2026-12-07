"""Cell-level precision, recall and F1, and source-column accuracy: the share of true
positives that also name the right source column. No combined score, since detection
and attribution have different ceilings.
"""

from __future__ import annotations

import pandas as pd

TRUE_ROW = "row_index"
TRUE_COL = "column_name"
SOURCE_COL = "source_column"


def cell_key(row_index: object, column_name: object) -> tuple[str, str]:
    """Normalize a cell identifier so CSV typing differences do not matter."""

    return str(row_index), str(column_name)


def cell_keys(df: pd.DataFrame) -> set[tuple[str, str]]:
    if TRUE_ROW not in df.columns or TRUE_COL not in df.columns:
        raise ValueError(f"Expected columns '{TRUE_ROW}' and '{TRUE_COL}'.")
    return {cell_key(row[TRUE_ROW], row[TRUE_COL]) for _, row in df.iterrows()}


def precision_recall_f1(tp: int, fp: int, fn: int) -> dict[str, float | int]:
    precision = tp / (tp + fp) if tp + fp else 0.0
    recall = tp / (tp + fn) if tp + fn else 0.0
    f1 = 2 * precision * recall / (precision + recall) if precision + recall else 0.0
    return {
        "precision": precision,
        "recall": recall,
        "f1": f1,
        "tp": tp,
        "fp": fp,
        "fn": fn,
    }


def evaluate_predictions(
    log_df: pd.DataFrame,
    pred_df: pd.DataFrame,
    dataset: str = "",
    detector: str = "",
    pollution_level: float | None = None,
) -> pd.DataFrame:
    true_cells = cell_keys(log_df)
    pred_cells = cell_keys(pred_df)

    tp = len(true_cells & pred_cells)
    fp = len(pred_cells - true_cells)
    fn = len(true_cells - pred_cells)
    overall = precision_recall_f1(tp, fp, fn)

    if not detector:
        detector = infer_detector_name(pred_df)

    overall_row = {
        "dataset": dataset,
        "pollution_level": pollution_level,
        "detector": detector,
        **overall,
        **source_column_accuracy(log_df, pred_df),
    }

    return pd.DataFrame([overall_row])


def source_column_accuracy(log_df: pd.DataFrame, pred_df: pd.DataFrame) -> dict[str, float | int]:
    if SOURCE_COL not in log_df.columns or SOURCE_COL not in pred_df.columns:
        return {"source_column_accuracy": 0.0, "source_column_accuracy_n": 0}

    true_source = {
        cell_key(row[TRUE_ROW], row[TRUE_COL]): normalize_source_column(row[SOURCE_COL])
        for _, row in log_df.iterrows()
    }

    detected_tp = 0
    correct_source = 0
    for _, row in pred_df.iterrows():
        key = cell_key(row[TRUE_ROW], row[TRUE_COL])
        if key not in true_source:
            continue
        detected_tp += 1
        predicted_source = normalize_source_column(row[SOURCE_COL])
        if predicted_source == true_source[key]:
            correct_source += 1

    accuracy = correct_source / detected_tp if detected_tp else 0.0
    return {"source_column_accuracy": accuracy, "source_column_accuracy_n": detected_tp}


def normalize_source_column(value: object) -> str:
    if pd.isna(value):
        return ""
    return str(value)


def infer_detector_name(pred_df: pd.DataFrame) -> str:
    if "detector" in pred_df.columns and not pred_df["detector"].dropna().empty:
        return str(pred_df["detector"].dropna().iloc[0])
    return "unknown"
