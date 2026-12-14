"""Fit every baseline on window A only."""

from __future__ import annotations

import time

from reelshift.baselines.base import Recommender
from reelshift.baselines.hybrid import Hybrid
from reelshift.baselines.itemcf import ItemCF, like_matrix
from reelshift.baselines.simple import Content, Popularity
from reelshift.config import Config
from reelshift.data.catalog import Catalog, build_catalog, latest_per_pair
from reelshift.data.prepare import Prepared

METHODS = ("popularity", "content", "itemcf", "hybrid")


class LeakageError(AssertionError):
    pass


def fit_catalog(p: Prepared, cfg: Config) -> Catalog:
    t0 = p.cutoffs[0]
    cat = build_catalog(p.movies, p.user, p.item, p.rating, p.ts, t0, cfg.positive_threshold)
    if cat.fit_max_ts >= t0:
        raise LeakageError("catalog was fit on events at or after T0")
    return cat


def fit_baselines(p: Prepared, catalog: Catalog, cfg: Config) -> tuple[dict[str, Recommender],
                                                                        dict]:
    t0 = p.cutoffs[0]
    a = p.ts < t0
    if p.ts[a].max() >= t0:
        raise LeakageError("baseline fit input contains events at or after T0")
    started = time.perf_counter()
    u, i, r, _ = latest_per_pair(p.user[a], p.item[a], p.rating[a], p.ts[a])
    X = like_matrix(catalog, u, i, r >= cfg.positive_threshold)
    pop = Popularity(catalog)
    content = Content(catalog)
    cf = ItemCF(catalog, X, cfg.cf_neighbors, cfg.cf_shrinkage, cfg.cf_block_size)
    hybrid = Hybrid(catalog, {"itemcf": cf, "content": content, "popularity": pop},
                    cfg.hybrid_weights, cfg.rrf_k)
    info = {
        "fit_window": "A",
        "fit_events": int(a.sum()),
        "like_matrix": {"users": X.shape[0], "items": X.shape[1], "likes": int(X.nnz)},
        "itemcf": cf.stats,
        "fit_seconds": round(time.perf_counter() - started, 3),
    }
    return {"popularity": pop, "content": content, "itemcf": cf, "hybrid": hybrid}, info
