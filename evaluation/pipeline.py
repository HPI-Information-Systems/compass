"""Scores detector predictions against a pollution log."""

from __future__ import annotations

import pandas as pd

from evaluation.metrics import evaluate_predictions


def run_evaluation(
    predictions: dict[str, pd.DataFrame],
    log_df: pd.DataFrame,
    dataset: str = "",
    pollution_level: float | None = None,
) -> dict[str, object]:
    overall_df = pd.concat(
        [evaluate_predictions(log_df, pred_df, dataset=dataset, detector=name,
                              pollution_level=pollution_level)
         for name, pred_df in predictions.items()],
        ignore_index=True,
    )
    return {"overall": overall_df}
