"""Raha (Mahdavi et al., 2019) as the generic error-detection baseline.

- Raha labels its sampled tuples from the clean table (`clean_df`) instead of a human.
- Raha has no seed; `predict` seeds the global `random`/`numpy` RNGs.
- KBVD is off: it needs external knowledge bases.
- A shim re-adds pandas' removed `applymap`, which Raha uses.
- Raha's `multiprocessing.Pool()` uses every core and never closes, which ran out of
  memory under Slurm; `Pool` is patched to the job's CPUs and closes after `map()`.
- Raha predicts no source column.
"""

from __future__ import annotations

import multiprocessing
import os
import random
import tempfile
import uuid
from pathlib import Path

import numpy as np
import pandas as pd

from detection.detectors.base import Detector

try:
    import raha
    import raha.detection  # makes raha.Detection available
except ImportError as exc:
    raise ImportError('raha is not installed. Install it with: pip install -e ".[raha]"') from exc


if not hasattr(pd.DataFrame, "applymap"):
    pd.DataFrame.applymap = pd.DataFrame.map


_original_pool_class = multiprocessing.Pool


class _AutoClosingPool:
    """Pool that closes and joins after `map()` (raha leaves its workers alive)."""

    def __init__(self, processes=None, *args, **kwargs):
        self._pool = _original_pool_class(processes=processes, *args, **kwargs)

    def map(self, func, iterable, chunksize=None):
        try:
            return self._pool.map(func, iterable, chunksize=chunksize)
        finally:
            self._pool.close()
            self._pool.join()

    def __getattr__(self, name):
        return getattr(self._pool, name)


def _slurm_bounded_pool(processes=None, *args, **kwargs):
    if processes is None:
        slurm_cpus = os.environ.get("SLURM_CPUS_PER_TASK")
        if slurm_cpus is not None:
            processes = int(slurm_cpus)
        elif hasattr(os, "sched_getaffinity"):  # Linux only
            processes = len(os.sched_getaffinity(0))
        else:
            processes = os.cpu_count()
    return _AutoClosingPool(processes=processes, *args, **kwargs)


# raha looks up multiprocessing.Pool at call time, so this reaches its calls
multiprocessing.Pool = _slurm_bounded_pool


class RahaDetector(Detector):
    name = "raha"

    def __init__(
        self,
        clean_df: pd.DataFrame,
        labeling_budget: int = 20,
        error_detection_algorithms: tuple[str, ...] = ("PVD", "RVD", "OD"),
        verbose: bool = False,
        seed: int = 0,
    ) -> None:
        self.clean_df = clean_df
        self.labeling_budget = labeling_budget
        self.error_detection_algorithms = list(error_detection_algorithms)
        self.verbose = verbose
        self.seed = seed

    def predict(self, df: pd.DataFrame) -> pd.DataFrame:
        random.seed(self.seed)
        np.random.seed(self.seed)

        if list(df.columns) != list(self.clean_df.columns):
            raise ValueError("predict(df) columns must match clean_df columns (same order).")

        run_name = f"misfielded_raha_run_{uuid.uuid4().hex[:8]}"

        with tempfile.TemporaryDirectory() as tmp:
            dirty_path = Path(tmp) / "dirty.csv"
            clean_path = Path(tmp) / "clean.csv"
            df.to_csv(dirty_path, index=False)
            self.clean_df.to_csv(clean_path, index=False)

            detection = raha.Detection()
            detection.LABELING_BUDGET = self.labeling_budget
            detection.ERROR_DETECTION_ALGORITHMS = self.error_detection_algorithms
            detection.VERBOSE = self.verbose
            detection.SAVE_RESULTS = False

            detected_cells = detection.run(
                {"name": run_name, "path": str(dirty_path), "clean_path": str(clean_path)}
            )

        columns = list(df.columns)
        rows = [
            {"row_index": row_index, "column_name": columns[col_index], "detector": self.name}
            for (row_index, col_index) in detected_cells
        ]
        return pd.DataFrame(rows, columns=["row_index", "column_name", "detector"])