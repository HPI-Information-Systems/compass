"""srFn (Sun et al., ICDE 2020), reimplemented as a baseline; no code was published.

For each tuple, srFn looks for the permutation of its values that brings it
closest to its kappa nearest neighbours (maximum distance likelihood). For a
fixed neighbour set this is an assignment problem (Hungarian method); srFn
only tries the kappa-NN sets of the reference tuples as candidate neighbour
sets, pruned by a lower bound (Algorithm 2). Cells whose value moves are
flagged; the column the value moves to is the predicted source column.

Our choices where the paper leaves details open:
- value distance in [0, 1]: numbers 1 - exp(-|a - b| / std of the column),
  other values cosine distance of sentence embeddings (allowed in the paper),
  number vs. non-number 1, missing vs. missing 0;
- neighbours come from a seeded random reference sample of the table,
  excluding the tuple itself;
- a tuple is repaired when the best permutation is cheaper than leaving it
  as is by more than `min_gain` (relative; 0 = any improvement).
"""

from __future__ import annotations

import numpy as np
import pandas as pd
from scipy.optimize import linear_sum_assignment

from detection.config import EmbeddingsConfig
from detection.detectors.base import Detector
from detection.embeddings import EmbeddingBackend


class SrFnDetector(Detector):
    name = "srfn"

    def __init__(
        self,
        embeddings_config: EmbeddingsConfig | None = None,
        k: int = 5,
        n_reference: int = 1000,
        min_gain: float = 0.0,
        seed: int = 0,
    ) -> None:
        self.embeddings_config = embeddings_config or EmbeddingsConfig()
        self.k = k
        self.n_reference = n_reference
        self.min_gain = min_gain
        self.seed = seed

    def predict(self, df: pd.DataFrame) -> pd.DataFrame:
        columns = list(df.columns)
        cells = _Cells(df, EmbeddingBackend(self.embeddings_config.model, self.embeddings_config.device))

        rng = np.random.default_rng(self.seed)
        ref = np.sort(rng.choice(len(df), size=min(self.n_reference, len(df)), replace=False))

        # candidate neighbour sets: the k-NN of each reference tuple (identity alignment)
        ref_dist = np.stack([cells.distances(r, ref).trace(axis1=1, axis2=2) for r in ref])
        np.fill_diagonal(ref_dist, np.inf)
        k = min(self.k, len(ref) - 1)
        candidate_sets = np.argsort(ref_dist, axis=1)[:, :k]

        rows = []
        for pos in range(len(df)):
            d = cells.distances(pos, ref)  # (n_ref, m, m): d[l, i, j] = dist(t0[A_j], t_l[A_i])
            d[ref == pos] = np.inf  # never use the tuple itself as its own neighbour
            perm = self._best_permutation(d, candidate_sets)
            for i, j in enumerate(perm):
                if i != j:  # value now in column j belongs in column i
                    rows.append({"row_index": df.index[pos], "column_name": columns[j],
                                 "source_column": columns[i], "detector": self.name})
        return pd.DataFrame(rows, columns=["row_index", "column_name", "source_column", "detector"])

    def _best_permutation(self, d: np.ndarray, candidate_sets: np.ndarray) -> np.ndarray:
        m = d.shape[1]
        identity = np.arange(m)
        # lower bound per neighbour: each attribute takes its cheapest value (Formula 11)
        lower = d.min(axis=2).sum(axis=1)
        identity_cost = np.trace(d, axis1=1, axis2=2)
        set_lower = lower[candidate_sets].sum(axis=1)
        set_identity = identity_cost[candidate_sets].sum(axis=1)

        best_cost, best_perm = np.inf, identity
        for s in np.argsort(set_lower):
            if set_lower[s] >= best_cost or not np.isfinite(set_lower[s]):
                break
            w = d[candidate_sets[s]].sum(axis=0)
            rows, cols = linear_sum_assignment(w)
            cost = w[rows, cols].sum()
            if cost < best_cost:
                best_cost, best_perm = cost, cols
        baseline = set_identity[np.isfinite(set_identity)].min(initial=np.inf)
        if best_cost < (1 - self.min_gain) * baseline:
            return best_perm
        return identity


class _Cells:
    """Value distances between table cells, with embeddings computed once per unique string."""

    def __init__(self, df: pd.DataFrame, backend: EmbeddingBackend) -> None:
        self.m = df.shape[1]
        values = df.astype(object).where(df.notna(), None).to_numpy()
        self.missing = pd.isna(df).to_numpy()
        self.num = df.apply(pd.to_numeric, errors="coerce").to_numpy(dtype=float)
        self.is_num = ~np.isnan(self.num)
        scale = np.nanstd(self.num, axis=0)
        self.scale = np.where((scale > 0) & np.isfinite(scale), scale, 1.0)

        text = np.where(self.is_num | self.missing, "", values.astype(str))
        uniques, inverse = np.unique(text, return_inverse=True)
        emb = backend.encode([str(u) for u in uniques]).astype(np.float32)
        self.emb = emb[inverse.reshape(text.shape)]  # (n, m, dim)

    def distances(self, pos: int, ref: np.ndarray) -> np.ndarray:
        """d[l, i, j] = distance between value t0[A_j] placed in A_i and t_l[A_i]."""

        # text: cosine distance, (n_ref, m_i, m_j)
        cos = np.einsum("lid,jd->lij", self.emb[ref], self.emb[pos])
        d = np.clip(1.0 - cos, 0.0, 1.0)

        # numbers: scaled absolute difference in the target column i
        a = self.num[pos][None, None, :]          # value t0[A_j]
        b = self.num[ref][:, :, None]             # t_l[A_i]
        num_d = 1.0 - np.exp(-np.abs(a - b) / self.scale[None, :, None])
        both_num = self.is_num[pos][None, None, :] & self.is_num[ref][:, :, None]
        d = np.where(both_num, num_d, d)

        one_num = self.is_num[pos][None, None, :] ^ self.is_num[ref][:, :, None]
        d = np.where(one_num, 1.0, d)

        miss_a = self.missing[pos][None, None, :]
        miss_b = self.missing[ref][:, :, None]
        d = np.where(miss_a & miss_b, 0.0, np.where(miss_a | miss_b, 1.0, d))
        return d
