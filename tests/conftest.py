from __future__ import annotations

import numpy as np
import pytest

from reelshift.config import FIXTURE_DIR, load_config
from reelshift.data.movielens import read_dat_dir
from reelshift.data.prepare import Prepared, prepare
from reelshift.data.split import events_hash
from reelshift.data.validate import validate

TINY_CUTOFFS = {"T0": 1000, "T1": 2000, "T2": 3000}


@pytest.fixture(scope="session")
def cfg():
    return load_config()


def make_prepared(movies, user, item, rating, ts, cutoffs=TINY_CUTOFFS, dataset_id="test"):
    order = np.lexsort((item, user, ts))
    user, item, rating, ts = (np.asarray(a)[order] for a in (user, item, rating, ts))
    manifest = {"cutoffs": dict(cutoffs), "source_sha256": "test",
                "input_events_sha256": events_hash(user, item, rating, ts)}
    return Prepared(dataset_id, movies, user.astype(np.int64), item.astype(np.int64),
                    rating.astype(np.float64), ts.astype(np.int64), manifest, {}, {})


@pytest.fixture(scope="session")
def tiny(cfg):
    clean = validate(read_dat_dir(FIXTURE_DIR / "tiny"), cfg.allowed_ratings)
    return make_prepared(clean.movies, clean.user, clean.item, clean.rating, clean.ts)


@pytest.fixture(scope="session")
def demo(cfg):
    return prepare("fixture", cfg, write=False)


@pytest.fixture(scope="session")
def trained_models(demo, cfg, tmp_path_factory):
    """Quick tower + ranker bundles on the fixture, shared by ranking and serving tests."""
    import dataclasses

    from reelshift.baselines.registry import fit_catalog
    from reelshift.ranking.ranker import train_rankers
    from reelshift.retrieval.features import build_rows
    from reelshift.retrieval.train import train_variant

    q = dataclasses.replace(cfg, tower={**cfg.tower, "max_epochs": 2, "holdout_rows": 300},
                            ranker={**cfg.ranker, "max_rounds": 60})
    root = tmp_path_factory.mktemp("m3")
    cat = fit_catalog(demo, q)
    tr = build_rows(demo, cat, q)
    for name, rec in (("tower", True), ("tower_long_only", False)):
        train_variant(demo, q, name, rec, True, 42, tr, cat, root / "models" / name)
    report = train_rankers(demo, q, root / "reports", root / "models")
    return q, root, report
