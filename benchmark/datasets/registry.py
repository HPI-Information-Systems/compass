"""Clean tables at `data/clean/<name>/clean.csv`; Raha datasets are downloaded if missing."""

from __future__ import annotations

from pathlib import Path

import pandas as pd

from benchmark.datasets.download import RAHA_DATASETS, download_dataset

DATA_DIR = Path("data/clean")


def load_dataset(name: str) -> pd.DataFrame:
    path = DATA_DIR / name / "clean.csv"
    if not path.exists():
        if name not in RAHA_DATASETS:
            raise FileNotFoundError(f"{path} not found, and '{name}' is not a Raha dataset ({RAHA_DATASETS}).")
        path = download_dataset(name, DATA_DIR / name)
    return pd.read_csv(path)
