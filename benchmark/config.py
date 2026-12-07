"""Benchmark configuration. The YAML loader is a copy of detection/config.py's:
the components share no code.
"""

from __future__ import annotations

import warnings
from dataclasses import dataclass, field, fields, is_dataclass
from pathlib import Path
from typing import Any, get_type_hints

import yaml


@dataclass
class PollutionConfig:
    rate: float = 0.05
    mechanisms: list[str] = field(default_factory=lambda: ["insertion", "swap", "shift"])
    # columns per shift window
    shift_width: int = 3
    # positions each value moves within the window
    shift_offset: int = 1

    def __post_init__(self) -> None:
        if self.shift_width < 3:
            raise ValueError(f"shift_width must be >= 3, got {self.shift_width}.")
        if not (1 <= self.shift_offset <= self.shift_width - 1):
            raise ValueError(
                f"shift_offset must satisfy 1 <= shift_offset <= shift_width - 1 "
                f"(shift_width={self.shift_width}), got {self.shift_offset}."
            )


@dataclass
class BenchmarkConfig:
    dataset: str = "movies_1"
    seed: int = 0
    pollution: PollutionConfig = field(default_factory=PollutionConfig)


def _merge_into_dataclass(cls: type, data: dict[str, Any]) -> Any:
    type_hints = get_type_hints(cls)
    kwargs: dict[str, Any] = {}
    for f in fields(cls):
        if f.name not in data:
            continue
        value = data[f.name]
        field_type = type_hints[f.name]
        if is_dataclass(field_type) and isinstance(value, dict):
            kwargs[f.name] = _merge_into_dataclass(field_type, value)
        else:
            kwargs[f.name] = value
    return cls(**kwargs)


def load_config(path: str | Path) -> BenchmarkConfig:
    with open(path) as fh:
        raw = yaml.safe_load(fh) or {}
    if not raw:
        warnings.warn(f"Loaded empty config from {path}. Using defaults.")
    return _merge_into_dataclass(BenchmarkConfig, raw)
