"""Detection configuration: dataclasses and a YAML loader that ignores unknown keys."""

from __future__ import annotations

import warnings
from dataclasses import dataclass, field, fields, is_dataclass
from pathlib import Path
from typing import Any, get_type_hints

import yaml


@dataclass
class EmbeddingsConfig:
    model: str = "all-MiniLM-L6-v2"
    device: str | None = None
    # values sampled per column to build its centroid embedding
    embedding_value_sample: int = 20


@dataclass
class CompassConfig:
    """Defaults match `CompassDetector`. Thresholds are cutoffs on the z-scored margins."""

    use_profile: bool = True
    use_embedding: bool = True
    use_llm: bool = False

    profile_margin_threshold: float = -3.0
    embed_margin_threshold: float = -3.0

    top_k: int = 3

    # model name recorded in results
    llm_model: str | None = None
    # OpenAI-compatible endpoint (vLLM), required when use_llm. Env: LLM_BASE_URL
    llm_base_url: str | None = None
    # vLLM --served-model-name; None reuses llm_model. Env: LLM_REMOTE_MODEL
    llm_remote_model: str | None = None
    llm_max_concurrency: int = 4
    llm_temperature: float | None = 0.0
    # "vllm" or "openai"
    llm_api: str = "vllm"
    # OpenAI reasoning models only; None = model default
    llm_reasoning_effort: str | None = None
    # "verify" (COMPASS) or "neutral" (LLM-only baseline)
    llm_prompt: str = "verify"

    margins_row_fraction: float = 1.0


@dataclass
class RahaConfig:
    labeling_budget: int = 20
    # KBVD is left out: it needs external knowledge-base files
    algorithms: list[str] = field(default_factory=lambda: ["PVD", "RVD", "OD"])


@dataclass
class SrFnConfig:
    k: int = 5                # neighbours per candidate set
    n_reference: int = 1000   # reference sample the neighbours come from
    min_gain: float = 0.0     # relative cost reduction required to repair a tuple


@dataclass
class DetectionConfig:
    seed: int = 0
    # ablations are configurations of `compass`; `raha` and `srfn` are the baselines
    detectors: list[str] = field(default_factory=lambda: ["compass"])
    embeddings: EmbeddingsConfig = field(default_factory=EmbeddingsConfig)
    compass: CompassConfig = field(default_factory=CompassConfig)
    raha: RahaConfig = field(default_factory=RahaConfig)
    srfn: SrFnConfig = field(default_factory=SrFnConfig)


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


def load_config(path: str | Path) -> DetectionConfig:
    with open(path) as fh:
        raw = yaml.safe_load(fh) or {}
    if not raw:
        warnings.warn(f"Loaded empty config from {path}. Using defaults.")
    return _merge_into_dataclass(DetectionConfig, raw)
