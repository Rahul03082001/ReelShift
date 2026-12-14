"""Reciprocal-rank-fusion hybrid of item-CF, genre content and popularity.

fused(j) = sum_s weight_s / (rrf_k + rank_s(j)), ranks 1-based, top `budget` per source.
Only a source's *supported* candidates vote (a CF list padded with popularity backfill
must not count that padding as CF evidence). The union is deduplicated, ordered by
(fused desc, tie-break asc), backfilled from popularity if short, then truncated.
An empty history returns the popularity list, flagged as a fallback.
"""

from __future__ import annotations

import numpy as np

from reelshift.baselines.base import RankedList, Recommender, eligible_mask
from reelshift.data.catalog import Catalog


class Hybrid(Recommender):
    name = "hybrid"

    def __init__(self, catalog: Catalog, sources: dict[str, Recommender],
                 weights: dict[str, float], rrf_k: int):
        super().__init__(catalog)
        missing = set(weights) - set(sources)
        if missing:
            raise ValueError(f"weights for unknown sources: {missing}")
        self.sources = {k: sources[k] for k in weights}
        self.weights = weights
        self.rrf_k = rrf_k

    def recommend(self, liked: np.ndarray, exclude: np.ndarray, budget: int,
                  ctx=None) -> RankedList:
        pop = self.sources["popularity"]
        if liked.size == 0:
            r = pop.recommend(liked, exclude, budget)
            return RankedList(self.name, r.idx, r.scores, r.supported, fallback=True,
                              provenance=[{"popularity": k + 1} for k in range(len(r))],
                              stats={"union_size": len(r), "source_supplied": {}})
        fused: dict[int, float] = {}
        prov: dict[int, dict[str, int]] = {}
        supplied: dict[str, int] = {}
        for name, rec in self.sources.items():
            lst = rec.recommend(liked, exclude, budget, ctx)
            supplied[name] = int(lst.supported.sum())
            w = self.weights[name]
            for rank, (j, sup) in enumerate(zip(lst.idx.tolist(), lst.supported.tolist(),
                                                strict=True), start=1):
                if not sup:
                    continue
                fused[j] = fused.get(j, 0.0) + w / (self.rrf_k + rank)
                prov.setdefault(j, {})[name] = rank
        cand = np.fromiter(fused.keys(), dtype=np.int64, count=len(fused))
        score = np.fromiter(fused.values(), dtype=np.float64, count=len(fused))
        order = np.lexsort((self.catalog.tiebreak[cand], -score))
        top, top_score = cand[order][:budget], score[order][:budget]
        supported = np.ones(top.size, dtype=bool)
        n_elig = int(eligible_mask(self.catalog.n_items, exclude).sum())
        want = min(budget, n_elig)
        if top.size < want:  # backfill before truncating, never beyond the budget
            fill = pop.recommend(liked, np.concatenate([exclude, top]), want - top.size)
            top = np.concatenate([top, fill.idx])
            top_score = np.concatenate([top_score, np.zeros(fill.idx.size)])
            supported = np.concatenate([supported, np.zeros(fill.idx.size, dtype=bool)])
        provenance = [prov.get(int(j), {}) for j in top]
        final_from = {name: sum(1 for p in provenance if name in p) for name in self.sources}
        return RankedList(self.name, top, top_score, supported, provenance=provenance,
                          stats={"union_size": int(cand.size), "source_supplied": supplied,
                                 "final_from_source": final_from})

    def explain(self, liked: np.ndarray, j: int, provenance: dict[str, int] | None = None) -> str:
        provenance = provenance or {}
        for name in ("itemcf", "tower", "content", "popularity"):
            if name not in self.sources:
                continue
            if name in provenance:
                return self.sources[name].explain(liked, j)
        return "Popularity backfill"


def describe_provenance(provenance: dict[str, int]) -> str:
    labels = {"itemcf": "item-CF", "content": "genre", "popularity": "popularity",
              "tower": "two-tower"}
    if not provenance:
        return "backfill"
    return " · ".join(f"{labels.get(k, k)} #{v}" for k, v in sorted(provenance.items(),
                                                                     key=lambda x: x[1]))
