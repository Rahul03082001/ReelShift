"""Popularity and genre-content baselines."""

from __future__ import annotations

import numpy as np

from reelshift.baselines.base import Recommender
from reelshift.data.catalog import Catalog


class Popularity(Recommender):
    """Distinct A viewers with a positive latest rating; ties by item ID ascending."""

    name = "popularity"

    def score(self, liked: np.ndarray, ctx=None) -> np.ndarray:
        return self.catalog.pop_count.astype(np.float64)

    def explain(self, liked: np.ndarray, j: int) -> str:
        n = int(self.catalog.pop_count[j])
        return f"Popular: rated 4+ by {n} viewer{'s' if n != 1 else ''} in the training window"


class Content(Recommender):
    """Cosine between L2-normalised multi-hot genres and the viewer's liked-genre centroid."""

    name = "content"

    def __init__(self, catalog: Catalog):
        super().__init__(catalog)
        G = catalog.genres
        norms = np.linalg.norm(G, axis=1, keepdims=True)
        # Unknown / missing genres give a zero vector (score 0), never NaN.
        self.Gn = np.divide(G, norms, out=np.zeros_like(G), where=norms > 0)

    def user_vector(self, liked: np.ndarray) -> np.ndarray:
        if liked.size == 0:
            return np.zeros(self.Gn.shape[1])
        u = self.Gn[liked].mean(axis=0)
        n = np.linalg.norm(u)
        return u / n if n > 0 else np.zeros_like(u)

    def score(self, liked: np.ndarray, ctx=None) -> np.ndarray:
        return self.Gn @ self.user_vector(liked)

    def explain(self, liked: np.ndarray, j: int) -> str:
        u = self.user_vector(liked)
        shared = [(u[g], self.catalog.genre_vocab[g])
                  for g in np.flatnonzero(self.catalog.genres[j]) if u[g] > 0]
        if not shared:
            return "No genre overlap with your likes (backfill)"
        shared.sort(key=lambda x: (-x[0], x[1]))
        return "Matches genres you like: " + ", ".join(name for _, name in shared[:2])
