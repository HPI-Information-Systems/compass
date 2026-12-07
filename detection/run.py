"""Run the configured detectors on a (polluted) table."""

from __future__ import annotations

from pathlib import Path

import pandas as pd

from detection.config import DetectionConfig
from detection.detectors.compass_detector import CompassDetector
from detection.detectors.registry import build_detector


def run_detection(
    polluted_df: pd.DataFrame,
    config: DetectionConfig,
    clean_df: pd.DataFrame | None = None,
    margins_path: str | Path | None = None,
    stats: dict | None = None
) -> dict[str, pd.DataFrame]:
    """Returns {detector name: predictions}; fills `stats` with each detector's
    `last_stats`. `margins_path` is for COMPASS, `clean_df` for Raha.
    """

    predictions = {}
    for detector_name in config.detectors:
        detector = build_detector(detector_name, config, clean_df)
        if margins_path is not None and isinstance(detector, CompassDetector):
            detector.save_margins_path = str(margins_path)
        predictions_df = detector.predict(polluted_df)
        if stats is not None:
            stats[detector_name] = getattr(detector, "last_stats", {})
        predictions[detector_name] = predictions_df

    return predictions
