"""Detector interface."""

from __future__ import annotations

from abc import ABC, abstractmethod

import pandas as pd


class Detector(ABC):
    name: str = "detector"

    @abstractmethod
    def predict(self, df: pd.DataFrame) -> pd.DataFrame:
        """Predictions with at least `row_index` and `column_name`."""
