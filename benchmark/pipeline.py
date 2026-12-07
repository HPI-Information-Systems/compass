from __future__ import annotations

import pandas as pd

from benchmark.config import BenchmarkConfig
from benchmark.datasets.registry import load_dataset
from benchmark.polluter import pollute


def generate_benchmark(config: BenchmarkConfig) -> dict[str, pd.DataFrame]:
    """Pollute `config.dataset`; returns the polluted table and the pollution log."""

    clean_df = load_dataset(config.dataset)
    polluted_df, log_df = pollute(clean_df, config.pollution, seed=config.seed)

    return {"polluted": polluted_df, "pollution_log": log_df}
