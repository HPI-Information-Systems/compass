"""Sentence-transformers embeddings, one cached model per process."""

from __future__ import annotations

import numpy as np
from sentence_transformers import SentenceTransformer

_MODEL_CACHE: dict[tuple[str, str | None], SentenceTransformer] = {}


class EmbeddingBackend:
    def __init__(self, model_name: str, device: str | None = None) -> None:
        self.model_name = model_name
        self.device = device

    def _model(self) -> SentenceTransformer:
        key = (self.model_name, self.device)
        if key not in _MODEL_CACHE:
            _MODEL_CACHE[key] = SentenceTransformer(self.model_name, device=self.device)
        return _MODEL_CACHE[key]

    def encode(self, texts: list[str]) -> np.ndarray:
        """L2-normalized embeddings, shape (n_texts, dim)."""

        return self._model().encode(texts, normalize_embeddings=True)
