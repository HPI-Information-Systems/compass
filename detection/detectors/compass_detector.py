"""COMPASS. Layer 1 flags a cell if its profile or embedding margin (fit to its own
column minus best fit to another column, z-scored over the table) is below the
threshold. The source column comes from the embedding signal if it fired, else from
the profile signal. Layer 2 sends every flagged cell to an LLM, which confirms (and
may re-attribute), vetoes or abstains. Empty cells are never flagged.
"""

from __future__ import annotations

import time
import warnings
from pathlib import Path

import numpy as np
import pandas as pd

from detection.column_profile import (
    best_profile_fit,
    profile_fit_distance,
    table_value_features,
    value_feature_centroids_and_std,
)
from detection.config import EmbeddingsConfig
from detection.detectors.base import Detector
from detection.detectors.llm_verifier import LLMVerifier
from detection.embeddings import EmbeddingBackend


def _zscore(series: pd.Series, mean: float, std: float) -> pd.Series:
    """A zero std (a signal that never varies) maps to all zeros."""
    if std == 0 or not np.isfinite(std):
        return pd.Series(0.0, index=series.index)
    return (series - mean) / std


class CompassDetector(Detector):
    name = "compass"

    def __init__(
        self,
        embeddings_config: EmbeddingsConfig | None = None,
        top_k: int = 3,
        profile_margin_threshold: float = -3.0,
        embed_margin_threshold: float = -3.0,
        seed: int = 0,
        use_profile: bool = True,
        use_embedding: bool = True,
        use_llm: bool = False,
        llm_verifier: LLMVerifier | None = None,
        save_margins_path: str | None = None,
        margins_row_fraction: float = 1.0,
    ) -> None:
        self.embeddings_config = embeddings_config or EmbeddingsConfig()
        self.top_k = top_k
        self.profile_margin_threshold = profile_margin_threshold
        self.embed_margin_threshold = embed_margin_threshold
        self.seed = seed
        self.use_profile = use_profile
        self.use_embedding = use_embedding
        self.use_llm = use_llm
        self._llm_verifier = llm_verifier
        # all-cells margins file for the analysis scripts
        self.save_margins_path = save_margins_path
        self.margins_row_fraction = margins_row_fraction

    def _verifier(self) -> LLMVerifier:
        if self._llm_verifier is None:
            self._llm_verifier = LLMVerifier()
        return self._llm_verifier

    def predict(self, df: pd.DataFrame) -> pd.DataFrame:
        if not self.use_profile and not self.use_embedding:
            warnings.warn("CompassDetector: both Layer-1 signals are off, so nothing is flagged.")
            self.last_stats = {
                "llm_seconds": 0.0, "llm_requests": 0,
                "llm_failed_requests": 0, "llm_failures_by_reason": {},
                "n_cells": int(len(df) * len(df.columns)),
            }
            return _empty_predictions()

        llm_seconds = 0.0
        llm_requests = 0
        llm_prompt_tokens = 0
        llm_completion_tokens = 0
        llm_total_tokens = 0

        # scope the verifier's cumulative failure counters to this run
        if self.use_llm:
            self._verifier().reset_stats()

        columns = list(df.columns)
        feature_tables = table_value_features(df)
        profile_centroids, std = value_feature_centroids_and_std(feature_tables)

        backend = EmbeddingBackend(self.embeddings_config.model, self.embeddings_config.device)
        embed_centroids = _compute_embedding_centroids(
            df, backend, self.embeddings_config.embedding_value_sample, self.seed
        )
        centroid_matrix = np.stack([embed_centroids[c] for c in columns])

        per_col = {}
        raw_profile_all, raw_embed_all = [], []
        for i, col in enumerate(columns):
            feats = feature_tables[col]

            own_profile_dist = profile_fit_distance(feats, profile_centroids[col], std)
            best_profile_dist, best_profile_col = best_profile_fit(
                feats, profile_centroids, std, exclude=col, columns=columns
            )
            profile_margin_raw = best_profile_dist - own_profile_dist

            cell_embeddings = backend.encode(df[col].fillna("").astype(str).tolist()).astype(np.float32)
            sims = cell_embeddings @ centroid_matrix.T
            own_sim = sims[:, i]
            other_sims = np.delete(sims, i, axis=1)
            other_columns = [c for c in columns if c != col]

            best_other_idx = other_sims.argmax(axis=1)
            best_other_sim = other_sims[np.arange(len(other_sims)), best_other_idx]
            embed_best_col = pd.Series(
                np.array(other_columns)[best_other_idx], index=feats.index
            )
            embed_margin_raw = pd.Series(own_sim, index=feats.index) - pd.Series(best_other_sim, index=feats.index)

            k = min(self.top_k, other_sims.shape[1])
            topk_idx = np.argsort(-other_sims, axis=1)[:, :k]
            topk_cols = pd.DataFrame(np.array(other_columns)[topk_idx], index=feats.index)

            per_col[col] = {
                "feats_index": feats.index,
                "profile_margin_raw": profile_margin_raw,
                "embed_margin_raw": embed_margin_raw,
                "best_profile_col": best_profile_col,
                "embed_best_col": embed_best_col,
                "topk_cols": topk_cols,
                "other_columns": other_columns,
            }
            raw_profile_all.append(profile_margin_raw)
            raw_embed_all.append(embed_margin_raw)

        profile_concat = pd.concat(raw_profile_all)
        embed_concat = pd.concat(raw_embed_all)
        profile_mean, profile_std = float(profile_concat.mean()), float(profile_concat.std(ddof=0))
        embed_mean, embed_std = float(embed_concat.mean()), float(embed_concat.std(ddof=0))

        rows = []
        margin_rows = []
        margin_index = df.index
        if self.save_margins_path is not None and self.margins_row_fraction < 1.0:
            # a uniform sample keeps the clean/misfielded ratio
            n = round(self.margins_row_fraction * len(df))
            rng = np.random.default_rng(self.seed)
            margin_index = pd.Index(rng.choice(df.index, size=n, replace=False))
        for col in columns:
            d = per_col[col]
            idx = d["feats_index"]

            profile_margin = _zscore(d["profile_margin_raw"], profile_mean, profile_std)
            embed_margin = _zscore(d["embed_margin_raw"], embed_mean, embed_std)

            profile_flag = (
                (profile_margin < self.profile_margin_threshold)
                if self.use_profile else pd.Series(False, index=idx)
            )
            if not self.use_embedding:
                embed_flag = pd.Series(False, index=idx)
            else:
                embed_flag = embed_margin < self.embed_margin_threshold

            # an empty cell cannot be misfielded
            # margins and their z-scores still cover all cells
            flagged_mask = (profile_flag | embed_flag) & df[col].notna()
            source_col = d["best_profile_col"].where(~embed_flag, d["embed_best_col"])

            if self.use_llm and len(d["other_columns"]) >= 2:
                routed_mask = flagged_mask.copy()
            else:
                routed_mask = pd.Series(False, index=idx)

            vetoed_mask = pd.Series(False, index=idx)
            if routed_mask.any():
                llm_requests += int(routed_mask.sum())
                t_llm = time.perf_counter()
                source_col, vetoed_mask = self._llm_verify(
                    df, col, idx[routed_mask], d["topk_cols"], source_col
                )
                llm_seconds += time.perf_counter() - t_llm

                usage = getattr(self._verifier(), "last_usage", {}) or {}
                llm_prompt_tokens += usage.get("prompt_tokens", 0) or 0
                llm_completion_tokens += usage.get("completion_tokens", 0) or 0
                llm_total_tokens += usage.get("total_tokens", 0) or 0

            flagged_mask = flagged_mask & ~vetoed_mask

            for j in idx[flagged_mask]:
                reason = "+".join(
                    name for name, fired in (
                        ("profile", bool(profile_flag[j])),
                        ("embedding", bool(embed_flag[j])),
                        ("llm", bool(routed_mask[j])),
                    ) if fired
                )
                rows.append({
                    "row_index": j,
                    "column_name": col,
                    "source_column": source_col[j],
                    "profile_margin": float(profile_margin[j]),
                    "embed_margin": float(embed_margin[j]),
                    "profile_margin_raw": float(d["profile_margin_raw"][j]),
                    "embed_margin_raw": float(d["embed_margin_raw"][j]),
                    "embed_best_column": d["embed_best_col"][j],
                    "reason": reason,
                    "detector": self.name,
                })

            if self.save_margins_path is not None:
                for j in idx[idx.isin(margin_index)]:
                    margin_rows.append({
                        "row_index": j,
                        "column_name": col,
                        "profile_margin": float(profile_margin[j]),
                        "embed_margin": float(embed_margin[j]),
                        "profile_margin_raw": float(d["profile_margin_raw"][j]),
                        "embed_margin_raw": float(d["embed_margin_raw"][j]),
                        "flagged": bool(flagged_mask[j]),
                    })

        if self.save_margins_path is not None and margin_rows:
            Path(self.save_margins_path).parent.mkdir(parents=True, exist_ok=True)
            pd.DataFrame(margin_rows).to_csv(self.save_margins_path, index=False)

        llm_failed_requests = 0
        llm_failures_by_reason: dict = {}
        if self.use_llm:
            verifier = self._verifier()
            llm_failed_requests = sum(verifier.total_failures.values())
            llm_failures_by_reason = dict(verifier.total_failures)

        self.last_stats = {
            "llm_seconds": llm_seconds,
            "llm_requests": llm_requests,
            "llm_failed_requests": llm_failed_requests,
            "llm_failures_by_reason": llm_failures_by_reason,
            "llm_prompt_tokens": llm_prompt_tokens,
            "llm_completion_tokens": llm_completion_tokens,
            "llm_total_tokens": llm_total_tokens,
            "n_cells": int(len(df) * len(df.columns)),
        }

        return pd.DataFrame(rows, columns=_PRED_COLUMNS)

    def _llm_verify(self, df, col, routed_index, topk_cols, source_col):
        """Returns (source columns with re-attributions, vetoed mask)."""
        result = source_col.copy()
        vetoed = pd.Series(False, index=source_col.index)

        cases = []
        for j in routed_index:
            candidate_columns = topk_cols.loc[j].tolist()
            cases.append((df.loc[j].to_dict(), col, candidate_columns))

        verdicts = self._verifier().verify_many(cases)
        for j, verdict in zip(routed_index, verdicts):
            if verdict is None:
                continue
            if verdict == col:
                vetoed[j] = True
            else:
                result[j] = verdict
        return result, vetoed


_PRED_COLUMNS = [
    "row_index",
    "column_name",
    "source_column",
    "profile_margin",
    "embed_margin",
    "profile_margin_raw",
    "embed_margin_raw",
    "embed_best_column",
    "reason",
    "detector",
]


def _empty_predictions() -> pd.DataFrame:
    return pd.DataFrame(columns=_PRED_COLUMNS)


def _sample_values(series: pd.Series, value_sample: int, seed: int) -> list[str]:
    values = series.dropna().astype(str)
    unique_values = values.unique()
    if len(unique_values) > value_sample:
        rng = np.random.default_rng(seed)
        unique_values = rng.choice(unique_values, size=value_sample, replace=False)
    return list(unique_values)


def _compute_embedding_centroids(df, backend, value_sample, seed):
    """Re-normalized mean embedding of sampled distinct values per column."""
    centroids = {}
    for col in df.columns:
        samples = _sample_values(df[col], value_sample, seed)
        if not samples:
            samples = [""]
        embeddings = backend.encode(samples).astype(np.float32)
        centroid = embeddings.mean(axis=0)
        norm = np.linalg.norm(centroid)
        centroids[col] = centroid / norm if norm > 0 else centroid
    return centroids