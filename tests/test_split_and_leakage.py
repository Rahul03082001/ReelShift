"""Chronological split, locked window and leakage guarantees."""

from __future__ import annotations

import numpy as np
import pytest

from reelshift.baselines.registry import fit_baselines, fit_catalog
from reelshift.data.catalog import model_inputs
from reelshift.data.movielens import DataError
from reelshift.data.prepare import Prepared
from reelshift.data.split import assign_windows, build_manifest, compute_cutoffs
from reelshift.evaluation.examples import LockedWindowError, build_decisions


def _with(p: Prepared, user, item, rating, ts) -> Prepared:
    """Same manifest (cutoffs held fixed), extra or modified events."""
    order = np.lexsort((item, user, ts))
    return Prepared(p.dataset_id, p.movies, user[order], item[order], rating[order], ts[order],
                    p.manifest, p.profile, p.ingestion)


def test_tied_timestamps_never_straddle_windows():
    ts = np.array([1, 2, 3, 5, 5, 5, 5, 5, 8, 9], dtype=np.int64)
    cuts = compute_cutoffs(ts, (0.4, 0.6, 0.9))
    win = assign_windows(ts, cuts)
    for t in np.unique(ts):
        assert np.unique(win[ts == t]).size == 1


def test_degenerate_split_is_rejected():
    ts = np.full(10, 7, dtype=np.int64)
    z = np.zeros(10, dtype=np.int64)
    with pytest.raises(DataError):
        build_manifest("x", z, z, z.astype(float), ts, (0.6, 0.75, 0.875), "h")


def test_manifest_is_deterministic(demo, cfg):
    p = demo
    m1 = build_manifest("fixture", p.user, p.item, p.rating, p.ts, cfg.split_fractions, "s")
    m2 = build_manifest("fixture", p.user, p.item, p.rating, p.ts, cfg.split_fractions, "s")
    assert m1 == m2
    assert m1["cutoffs"]["T0"] < m1["cutoffs"]["T1"] < m1["cutoffs"]["T2"]


def test_locked_window_is_refused(demo, cfg):
    cat = fit_catalog(demo, cfg)
    with pytest.raises(LockedWindowError):
        build_decisions(demo, cat, cfg, "D")


def test_decisions_respect_time_and_seen(demo, cfg):
    cat = fit_catalog(demo, cfg)
    ds = build_decisions(demo, cat, cfg, "C")
    assert ds.evaluable, "fixture must produce evaluable validation decisions"
    t1, t2 = demo.cutoffs[1], demo.cutoffs[2]
    users = [d.user for d in ds.primary]
    assert len(users) == len(set(users)), "exactly one primary decision per viewer"
    for d in ds.primary:
        assert t1 <= d.decision_ts < t2
        assert d.history.max_ts < d.decision_ts
        assert len(d.history.seen) >= cfg.min_prior_items
        seen_idx = {cat.idx(x) for x in d.history.seen}
        assert not (d.targets & seen_idx)
        # Events at the decision timestamp are held out, never part of the history.
        same_time = demo.item[(demo.user == d.user) & (demo.ts == d.decision_ts)]
        assert not (set(same_time.tolist()) & d.history.seen)
    for d in ds.cold:
        assert not d.history.seen


def test_later_events_cannot_change_earlier_decisions(demo, cfg):
    cat = fit_catalog(demo, cfg)
    models, _ = fit_baselines(demo, cat, cfg)
    before = {d.user: d for d in build_decisions(demo, cat, cfg, "C").primary}
    victim = next(d for d in before.values() if d.targets)
    unseen = next(int(x) for x in cat.item_ids if int(x) not in victim.history.seen)
    t2 = demo.cutoffs[2]
    # (1) add a later C event for the viewer, (2) flip every later rating of theirs.
    user, item, rating, ts = demo.user.copy(), demo.item.copy(), demo.rating.copy(), demo.ts.copy()
    later = (user == victim.user) & (ts > victim.decision_ts)
    rating[later] = 6 - rating[later]
    user = np.append(user, victim.user)
    item = np.append(item, unseen)
    rating = np.append(rating, 5.0)
    ts = np.append(ts, t2 - 1)
    p2 = _with(demo, user, item, rating, ts)
    assert fit_catalog(p2, cfg).pop_count.tolist() == cat.pop_count.tolist()
    after = {d.user: d for d in build_decisions(p2, cat, cfg, "C").primary}
    d2 = after[victim.user]
    assert d2.decision_ts == victim.decision_ts
    assert d2.history == victim.history
    liked, seen = model_inputs(cat, victim.history, cfg.max_history_positives)
    for name, model in models.items():
        a = model.recommend(liked, seen, cfg.budget)
        b = model.recommend(*model_inputs(cat, d2.history, cfg.max_history_positives),
                            cfg.budget)
        assert a.idx.tolist() == b.idx.tolist(), name
        assert np.array_equal(a.scores, b.scores), name


def test_test_window_changes_do_not_reach_fitted_models(demo, cfg):
    cat = fit_catalog(demo, cfg)
    models, _ = fit_baselines(demo, cat, cfg)
    rating = demo.rating.copy()
    d_mask = demo.ts >= demo.cutoffs[2]
    rating[d_mask] = 6 - rating[d_mask]
    p2 = _with(demo, demo.user.copy(), demo.item.copy(), rating, demo.ts.copy())
    cat2 = fit_catalog(p2, cfg)
    models2, _ = fit_baselines(p2, cat2, cfg)
    assert cat2.pop_count.tolist() == cat.pop_count.tolist()
    assert (models["itemcf"].S != models2["itemcf"].S).nnz == 0
    assert cat.fit_max_ts < demo.cutoffs[0]
