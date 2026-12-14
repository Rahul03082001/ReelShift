"""Shared ranking contract for every recommender.

Ordering is always (score desc, catalog tie-break asc), where the tie-break is
A-window popularity then item ID. Seen/hidden items are masked *before* selection.
"""

from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np

from reelshift.data.catalog import Catalog


@dataclass
class RankedList:
    method: str
    idx: np.ndarray                  # catalog indices in rank order (unique)
    scores: np.ndarray
    supported: np.ndarray            # True = the method's own signal; False = popularity backfill
    fallback: bool = False           # True = empty history, served the popularity fallback
    provenance: list[dict[str, int]] | None = None   # hybrid: {source: 1-based source rank}
    stats: dict = field(default_factory=dict)

    def __len__(self) -> int:
        return int(self.idx.size)

    def top(self, k: int) -> np.ndarray:
        return self.idx[:k]


def eligible_mask(n_items: int, exclude_idx: np.ndarray) -> np.ndarray:
    mask = np.ones(n_items, dtype=bool)
    if exclude_idx.size:
        mask[exclude_idx] = False
    return mask


def rank_eligible(scores: np.ndarray, exclude_idx: np.ndarray, tiebreak: np.ndarray,
                  budget: int) -> np.ndarray:
    if not np.all(np.isfinite(scores)):
        raise ValueError("non-finite scores")
    elig = np.flatnonzero(eligible_mask(scores.size, exclude_idx))
    order = np.lexsort((tiebreak[elig], -scores[elig]))
    return elig[order[:budget]]


class Recommender:
    name = "base"

    def __init__(self, catalog: Catalog):
        self.catalog = catalog

    def score(self, liked: np.ndarray, ctx=None) -> np.ndarray:  # pragma: no cover
        raise NotImplementedError

    def recommend(self, liked: np.ndarray, exclude: np.ndarray, budget: int,
                  ctx=None) -> RankedList:
        """`ctx` is an optional `UserContext`; baselines only need `liked`."""
        s = self.score(liked, ctx)
        top = rank_eligible(s, exclude, self.catalog.tiebreak, budget)
        return RankedList(self.name, top, s[top], s[top] > 0,
                          fallback=(liked.size == 0 and self.name != "popularity"))

    def explain(self, liked: np.ndarray, j: int) -> str:  # pragma: no cover - interface
        raise NotImplementedError
