"""Six profile features per value and std-scaled distances to the column centroids."""

from __future__ import annotations

import re

import pandas as pd

_DIGIT_RE = re.compile(r"\d")
_ALPHA_RE = re.compile(r"[A-Za-z]")
_LIST_SPLIT_RE = re.compile(r",")
_WORD_SPLIT_RE = re.compile(r"\s+")

VALUE_FEATURE_NAMES = (
    "is_numeric", "length", "word_count", "list_length", "digit_fraction", "alpha_fraction",
)


def _char_fraction(pattern: re.Pattern, text: str) -> float:
    return len(pattern.findall(text)) / len(text) if text else 0.0


def value_features(value: object) -> dict[str, float]:
    """`word_count` (free text) and `list_length` (comma-separated items) are kept
    separate on purpose.
    """

    if pd.isna(value):
        return {name: 0.0 for name in VALUE_FEATURE_NAMES}

    text = str(value)
    stripped = text.strip()
    return {
        "is_numeric": 1.0 if pd.notna(pd.to_numeric(pd.Series([value]), errors="coerce").iloc[0]) else 0.0,
        "length": float(len(text)),
        "word_count": float(len(_WORD_SPLIT_RE.split(stripped))) if stripped else 0.0,
        "list_length": float(len(_LIST_SPLIT_RE.split(text))),
        "digit_fraction": _char_fraction(_DIGIT_RE, text),
        "alpha_fraction": _char_fraction(_ALPHA_RE, text),
    }


def table_value_features(df: pd.DataFrame) -> dict[str, pd.DataFrame]:
    return {col: pd.DataFrame([value_features(v) for v in df[col]], index=df.index) for col in df.columns}


def value_feature_centroids_and_std(
    feature_tables: dict[str, pd.DataFrame],
) -> tuple[dict[str, pd.Series], pd.Series]:
    all_feats = pd.concat(feature_tables.values(), axis=0)
    std = all_feats.std(ddof=0).replace(0.0, 1.0)
    centroids = {col: feats.mean() for col, feats in feature_tables.items()}
    return centroids, std


def profile_fit_distance(feats: pd.DataFrame, centroid: pd.Series, std: pd.Series) -> pd.Series:
    scaled = (feats - centroid) / std
    return (scaled**2).sum(axis=1) ** 0.5


def best_profile_fit(
    feats: pd.DataFrame,
    centroids: dict[str, pd.Series],
    std: pd.Series,
    exclude: str,
    columns: list[str] | None = None,
) -> tuple[pd.Series, pd.Series]:
    """Per row: (distance, column) of the closest centroid other than `exclude`."""

    if columns is None:
        columns = list(centroids)

    best_dist, best_col = None, None
    for other_col in columns:
        if other_col == exclude:
            continue
        dist = profile_fit_distance(feats, centroids[other_col], std)
        if best_dist is None:
            best_dist, best_col = dist, pd.Series(other_col, index=feats.index)
        else:
            better = dist < best_dist
            best_dist = best_dist.where(~better, dist)
            best_col = best_col.where(~better, other_col)
    return best_dist, best_col
