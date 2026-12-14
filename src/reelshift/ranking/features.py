"""Second-stage features for a fixed candidate pool, computed through the serving path.

For one decision, the pool is the base tower's top `budget` unseen candidates. Every feature
comes from models frozen on window A plus the viewer's history before the decision time:
no viewer IDs, no item IDs, nothing computed from later events.

Missing source signals use explicit defaults plus a presence flag. If item-CF has no
co-like evidence for a candidate, `cf_score` is 0, `cf_rank` is the sentinel n_items + 1
and `in_cf_top` is 0. The same rule applies to the genre source.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from reelshift.baselines.base import rank_eligible
from reelshift.baselines.itemcf import ItemCF
from reelshift.baselines.simple import Content, Popularity
from reelshift.data.catalog import Catalog, UserContext
from reelshift.retrieval.bundle import TowerRetriever

FEATURES = (
    "tower_score", "tower_rank",
    "cf_score", "cf_max_sim", "cf_support", "cf_rank", "in_cf_top",
    "content_score", "content_rank", "in_content_top",
    "log_pop", "pop_rank", "in_pop_top",
    "recent_genre_aff", "dislike_genre_aff",
    "log_n_pos", "log_n_rated",
)
FEATURE_SETS = {
    "all": FEATURES,
    "no_cf": tuple(f for f in FEATURES if not (f.startswith("cf_") or f == "in_cf_top")),
    "no_recent": tuple(f for f in FEATURES if f != "recent_genre_aff"),
}
SCHEMA = "rank-v1: " + ",".join(FEATURES)


@dataclass
class Sources:
    catalog: Catalog
    tower: TowerRetriever     # the candidate pool comes from this model
    itemcf: ItemCF
    content: Content
    popularity: Popularity
    recent: int = 5


def _full_ranks(scores: np.ndarray, seen: np.ndarray, tiebreak: np.ndarray) -> np.ndarray:
    order = rank_eligible(scores, seen, tiebreak, scores.size)
    ranks = np.full(scores.size, scores.size + 1, dtype=np.float64)
    ranks[order] = np.arange(1, order.size + 1)
    return ranks


def _unit(v: np.ndarray) -> np.ndarray:
    n = np.linalg.norm(v)
    return v / n if n > 0 else np.zeros_like(v)


def pool_features(src: Sources, ctx: UserContext, budget: int,
                  tower_list=None) -> tuple[np.ndarray, np.ndarray]:
    """Return (pool catalog indices in tower order, feature matrix [pool, FEATURES]).

    `tower_list` lets the server pass the tower's RankedList it already computed (to time
    retrieval separately); it must come from `src.tower.recommend` with the same arguments.
    """
    if ctx.liked.size == 0:
        raise ValueError("ranking features need at least one liked item")
    cat = src.catalog
    n = cat.n_items
    rl = tower_list if tower_list is not None else \
        src.tower.recommend(ctx.liked, ctx.seen, budget, ctx)
    pool = rl.idx
    X = np.zeros((pool.size, len(FEATURES)), dtype=np.float64)
    col = {f: k for k, f in enumerate(FEATURES)}
    X[:, col["tower_score"]] = rl.scores
    X[:, col["tower_rank"]] = np.arange(1, pool.size + 1)

    s_cf = src.itemcf.score(ctx.liked)
    r_cf = _full_ranks(s_cf, ctx.seen, cat.tiebreak)
    sup = s_cf[pool] > 0
    X[:, col["cf_score"]] = s_cf[pool]
    X[:, col["cf_rank"]] = np.where(sup, r_cf[pool], n + 1)
    X[:, col["in_cf_top"]] = sup & (r_cf[pool] <= budget)
    block = src.itemcf.S[ctx.liked][:, pool].toarray()
    X[:, col["cf_max_sim"]] = block.max(axis=0)
    X[:, col["cf_support"]] = (block > 0).sum(axis=0)

    s_ct = src.content.score(ctx.liked)
    r_ct = _full_ranks(s_ct, ctx.seen, cat.tiebreak)
    sup = s_ct[pool] > 0
    X[:, col["content_score"]] = s_ct[pool]
    X[:, col["content_rank"]] = np.where(sup, r_ct[pool], n + 1)
    X[:, col["in_content_top"]] = sup & (r_ct[pool] <= budget)

    s_pop = src.popularity.score(ctx.liked)
    r_pop = _full_ranks(s_pop, ctx.seen, cat.tiebreak)
    X[:, col["log_pop"]] = np.log1p(s_pop[pool])
    X[:, col["pop_rank"]] = r_pop[pool]
    X[:, col["in_pop_top"]] = (s_pop[pool] > 0) & (r_pop[pool] <= budget)

    Gn = src.content.Gn
    recent = _unit(Gn[ctx.liked[:src.recent]].mean(axis=0))
    X[:, col["recent_genre_aff"]] = Gn[pool] @ recent
    if ctx.disliked.size:
        X[:, col["dislike_genre_aff"]] = Gn[pool] @ _unit(Gn[ctx.disliked].mean(axis=0))
    X[:, col["log_n_pos"]] = np.log1p(ctx.n_pos)
    X[:, col["log_n_rated"]] = np.log1p(ctx.n_rated)
    if not np.all(np.isfinite(X)):
        raise ValueError("non-finite ranking feature")
    return pool, X


def rrf_scores(X: np.ndarray, budget: int, rrf_k: int = 60) -> np.ndarray:
    """No-learning reference: reciprocal rank fusion of the four sources inside the pool."""
    col = {f: k for k, f in enumerate(FEATURES)}
    s = 1.0 / (rrf_k + X[:, col["tower_rank"]])
    for rank, flag in (("cf_rank", "in_cf_top"), ("content_rank", "in_content_top"),
                       ("pop_rank", "in_pop_top")):
        s = s + np.where(X[:, col[flag]] > 0, 1.0 / (rrf_k + X[:, col[rank]]), 0.0)
    return s


def select(X: np.ndarray, feature_set: str) -> np.ndarray:
    cols = [FEATURES.index(f) for f in FEATURE_SETS[feature_set]]
    return X[:, cols]
