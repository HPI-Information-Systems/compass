"""Build a detector by name from a `DetectionConfig`."""

from __future__ import annotations


import pandas as pd

from detection.config import DetectionConfig
from detection.detectors.base import Detector
from detection.detectors.compass_detector import CompassDetector


def build_detector(name: str, config: DetectionConfig, clean_df: pd.DataFrame | None = None) -> Detector:
    if name == "compass":
        return _build_compass(config)
    if name == "raha":
        from detection.detectors.raha_detector import RahaDetector

        if clean_df is None:
            raise ValueError("The 'raha' detector requires clean_df (its ground-truth reference table).")
        return RahaDetector(
            clean_df=clean_df,
            labeling_budget=config.raha.labeling_budget,
            error_detection_algorithms=tuple(config.raha.algorithms),
            seed=config.seed,
            verbose=True,
        )
    if name == "srfn":
        from detection.detectors.srfn_detector import SrFnDetector

        return SrFnDetector(
            config.embeddings,
            k=config.srfn.k,
            n_reference=config.srfn.n_reference,
            min_gain=config.srfn.min_gain,
            seed=config.seed,
        )
    raise ValueError(f"Unknown detector '{name}'. Known: compass, raha, srfn.")


def _build_compass(config: DetectionConfig) -> Detector:
    ca = config.compass

    llm_verifier = None
    if ca.use_llm:
        from detection.detectors.llm_verifier import LLMVerifier

        llm_verifier = LLMVerifier(
            model_name=ca.llm_model,
            base_url=ca.llm_base_url,
            remote_model=ca.llm_remote_model,
            max_concurrency=ca.llm_max_concurrency,
            temperature=ca.llm_temperature,
            api=ca.llm_api,
            reasoning_effort=ca.llm_reasoning_effort,
            prompt=ca.llm_prompt,
        )

    return CompassDetector(
        config.embeddings,
        seed=config.seed,
        use_profile=ca.use_profile,
        use_embedding=ca.use_embedding,
        use_llm=ca.use_llm,
        profile_margin_threshold=ca.profile_margin_threshold,
        embed_margin_threshold=ca.embed_margin_threshold,
        top_k=ca.top_k,
        margins_row_fraction=ca.margins_row_fraction,
        llm_verifier=llm_verifier,
    )
