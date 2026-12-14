"""Exact offline metrics. Binary gain; duplicates are a pipeline error, not extra credit."""

from __future__ import annotations

import math
from collections.abc import Sequence

import numpy as np


class DuplicateItemsError(ValueError):
    pass


def _check(ranked: Sequence[int], targets: set | frozenset) -> None:
    if len(set(ranked)) != len(ranked):
        raise DuplicateItemsError("ranked list contains duplicates (pipeline error)")
    if not targets:
        raise ValueError("metrics are positive-conditioned: targets must be non-empty")


def recall_at_k(ranked: Sequence[int], targets, k: int) -> float:
    _check(ranked, targets)
    return len(set(ranked[:k]) & set(targets)) / len(targets)


def hit_at_k(ranked: Sequence[int], targets, k: int) -> float:
    _check(ranked, targets)
    return 1.0 if set(ranked[:k]) & set(targets) else 0.0


def ndcg_at_k(ranked: Sequence[int], targets, k: int) -> float:
    _check(ranked, targets)
    tset = set(targets)
    dcg = sum(1.0 / math.log2(rank + 1)
              for rank, item in enumerate(ranked[:k], start=1) if item in tset)
    idcg = sum(1.0 / math.log2(rank + 1) for rank in range(1, min(k, len(tset)) + 1))
    return dcg / idcg


def coverage(slates: list[Sequence[int]], catalog_size: int) -> float:
    return len({x for s in slates for x in s}) / catalog_size


def slate_diversity(slate: Sequence[int], genres: np.ndarray) -> float | None:
    """Mean pairwise (1 - genre cosine). None if fewer than two valid genre vectors."""
    G = genres[list(slate)]
    norms = np.linalg.norm(G, axis=1)
    G = G[norms > 0] / norms[norms > 0, None]
    if G.shape[0] < 2:
        return None
    sim = G @ G.T
    iu = np.triu_indices(G.shape[0], k=1)
    return float(np.mean(1.0 - sim[iu]))


def head_items(tiebreak: np.ndarray, head_fraction: float) -> np.ndarray:
    """Boolean mask of the most popular `head_fraction` of the catalog.

    Popularity ties are broken by item ID (the catalog tie-break), so the head has
    exactly ceil(head_fraction * n) items.
    """
    n = tiebreak.size
    return tiebreak < math.ceil(head_fraction * n)


def long_tail_share(slates: list[Sequence[int]], head_mask: np.ndarray) -> float:
    slots = [x for s in slates for x in s]
    return float(np.mean([not head_mask[x] for x in slots])) if slots else float("nan")
