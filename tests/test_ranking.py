"""Milestone 3: tree evaluator, process isolation, ranker fit contract, features, validation."""

from __future__ import annotations

import dataclasses
import json
import subprocess
import sys
from types import SimpleNamespace

import numpy as np
import pytest

from reelshift.baselines.registry import fit_catalog
from reelshift.data.catalog import user_context
from reelshift.evaluation.examples import build_decisions
from reelshift.ranking.features import FEATURES, pool_features
from reelshift.ranking.ranker import (
    PoolReranker,
    RankData,
    build_sources,
    fit_ranker,
    load_ranker,
    taste_shift_tvd,
)
from reelshift.ranking.trees import TreeEnsemble, TreeFormatError
from reelshift.retrieval.bundle import BundleError


def _tree(feat, thr, left_val, right_val, default_left):
    return {"left_children": [1, -1, -1], "right_children": [2, -1, -1],
            "split_indices": [feat, 0, 0], "split_conditions": [thr, left_val, right_val],
            "default_left": [int(default_left), 0, 0], "split_type": [0, 0, 0],
            "categories": []}


def _model(trees, base="[2E-1]", names=("a", "b")):
    return {"learner": {"feature_names": list(names),
                        "learner_model_param": {"base_score": base},
                        "gradient_booster": {"name": "gbtree", "model": {"trees": trees}}}}


def test_tree_evaluator_semantics():
    ens = TreeEnsemble(_model([_tree(0, 0.5, 1.0, -1.0, True),
                               _tree(1, 2.0, 0.25, 0.5, False)]))
    X = np.array([[0.4, 1.0],      # left, left
                  [0.5, 2.0],      # equality goes right in both trees
                  [np.nan, np.nan]])  # missing: tree 1 default left, tree 2 default right
    np.testing.assert_allclose(ens.predict(X), [0.2 + 1.0 + 0.25, 0.2 - 1.0 + 0.5,
                                                0.2 + 1.0 + 0.5], atol=1e-7)
    with pytest.raises(TreeFormatError):
        ens.predict(np.zeros((2, 3)))
    bad = _tree(0, 0.5, 1.0, -1.0, True)
    bad["split_type"] = [1, 0, 0]
    with pytest.raises(TreeFormatError):
        TreeEnsemble(_model([bad]))


def test_xgboost_and_torch_never_share_a_process():
    code = ("import sys, reelshift.ranking.xgb_fit, reelshift.ranking.trees; "
            "assert 'torch' not in sys.modules, 'fit process imported torch'")
    subprocess.run([sys.executable, "-c", code], check=True)
    code = ("import sys, reelshift.ranking.ranker, reelshift.evaluation.run_validation; "
            "assert 'xgboost' not in sys.modules, 'serving path imported xgboost'")
    subprocess.run([sys.executable, "-c", code], check=True)


def _synthetic(seed=0, groups=40, size=12):
    rng = np.random.default_rng(seed)
    X = rng.normal(size=(groups * size, len(FEATURES)))
    y = np.zeros(groups * size, dtype=np.float32)
    for g in range(groups):
        if g % 5 == 0:
            continue                      # no target in the pool: all-identical labels
        k = int(np.argmax(X[g * size:(g + 1) * size, 0]))   # learnable: max of feature 0
        y[g * size + k] = 1.0
    return RankData(X, y, np.full(groups, size), np.arange(groups) * 10, np.ones(groups))


def test_fit_contract_parity_and_determinism(cfg, tmp_path):
    data = _synthetic()
    qcfg = dataclasses.replace(cfg, ranker={**cfg.ranker, "max_rounds": 30})
    w1, s1 = fit_ranker(data, "all", qcfg, tmp_path)
    w2, _ = fit_ranker(data, "all", qcfg, tmp_path)
    assert s1["groups_all_identical_labels"] == 8
    assert s1["refit_groups"] == 32 == s1["fit_groups"] + s1["early_stop_groups"]
    assert s1["parity_rows"] == 32 * 12 and s1["parity_max_abs_diff"] <= 1e-5
    assert (w1 / "ranker.json").read_bytes() == (w2 / "ranker.json").read_bytes()
    # It learned the planted rule: the top-scored row is the positive in most groups.
    s = TreeEnsemble.load(w1 / "ranker.json").predict(data.X.astype(np.float32))
    top = [int(np.argmax(s[g * 12:(g + 1) * 12])) for g in range(40) if g % 5]
    pos = [int(np.argmax(data.y[g * 12:(g + 1) * 12])) for g in range(40) if g % 5]
    assert np.mean(np.array(top) == np.array(pos)) > 0.8


def test_too_few_groups_keeps_fusion(cfg, tmp_path):
    from reelshift.ranking.ranker import RankerError

    with pytest.raises(RankerError, match="keep fusion order"):
        fit_ranker(_synthetic(groups=8), "all", cfg, tmp_path)
    assert not list(tmp_path.iterdir()), "a failed fit must not leave files behind"


def test_taste_shift_tvd_hand_worked():
    G = np.array([[1.0, 0.0]] * 5 + [[0.0, 1.0]] * 10)
    cat = SimpleNamespace(idx=lambda x: x, genres=G)
    h = SimpleNamespace(positives=tuple(range(15)))           # newest first
    assert taste_shift_tvd(h, cat, 10, 5) == pytest.approx(1.0)
    h = SimpleNamespace(positives=(0, 1, 2, 3, 5) + tuple(range(6, 15)))
    assert taste_shift_tvd(h, cat, 10, 5) == pytest.approx(0.8)
    assert taste_shift_tvd(SimpleNamespace(positives=(0, 1, 2)), cat, 10, 5) is None


# --------------------------------------------------------------------------- end to end
@pytest.fixture(scope="module")
def trained(trained_models):
    return trained_models


def test_features_follow_the_serving_path(demo, trained):
    q, root, _ = trained
    catalog, src, _ = build_sources(demo, q, "tower", root / "models")
    dec = build_decisions(demo, catalog, q, "C").evaluable[:25]
    col = {f: k for k, f in enumerate(FEATURES)}
    for d in dec:
        ctx = user_context(catalog, d.history, q.max_history_positives)
        pool, X = pool_features(src, ctx, q.budget)
        tower = src.tower.recommend(ctx.liked, ctx.seen, q.budget, ctx)
        np.testing.assert_array_equal(pool, tower.idx)
        assert np.isfinite(X).all()
        assert not set(pool.tolist()) & set(ctx.seen.tolist())
        nocf = X[:, col["cf_score"]] == 0
        assert (X[nocf, col["cf_rank"]] == catalog.n_items + 1).all()
        assert (X[nocf, col["in_cf_top"]] == 0).all()
        rr = PoolReranker(src, "r", lambda Z: Z[:, col["tower_rank"]], q.budget)
        out = rr.recommend(ctx.liked, ctx.seen, q.budget, ctx)
        assert sorted(out.idx.tolist()) == sorted(pool.tolist())   # reorder only
        np.testing.assert_array_equal(out.idx, pool[::-1])          # scores reverse order


def test_ranker_bundle_integrity(trained, tmp_path):
    import shutil

    _, root, _ = trained
    path = root / "models" / "ranker"
    pool_id = json.loads((root / "models" / "tower" / "bundle.json").read_text())["bundle_id"]
    ens, meta = load_ranker(path, pool_id)
    assert meta["fit_window"] == "B" and ens.n_trees == meta["training"]["n_trees"]
    with pytest.raises(BundleError, match="refit the ranker"):
        load_ranker(path, "not-the-tower")
    bad = tmp_path / "ranker"
    shutil.copytree(path, bad)
    (bad / "ranker.json").write_text((bad / "ranker.json").read_text().replace("1", "2", 1))
    with pytest.raises(BundleError, match="checksum"):
        load_ranker(bad, pool_id)


def test_validate_end_to_end(demo, trained):
    from reelshift.evaluation.run_validation import run

    q, root, report = trained
    r = run(demo, q, "C", reports_dir=root / "reports", models_root=root / "models")
    assert r["locked_test_opened"] is False
    lb = r["leaderboard"]
    assert {"popularity", "tower", "pool_rrf", "ranker", "ranker_no_cf",
            "ranker_no_recent"} <= set(lb)
    assert len({s["decisions"] for s in lb.values()}) == 1
    assert lb["ranker"]["recall@100"] == lb["tower"]["recall@100"]   # reorder only
    assert r["taste_shift"]["threshold_from_B"] == report["taste_shift"]["threshold"]
    assert sum(e["decisions"] for e in r["taste_shift"]["slices"].values()) == len(
        build_decisions(demo, fit_catalog(demo, q), q, "C").evaluable)
    assert r["selection"]["recommended"] in lb
    md = (root / "reports" / demo.dataset_id / "validation_C.md").read_text()
    assert md.startswith("# Validation")
    with pytest.raises(ValueError, match="window C only"):
        run(demo, q, "D", reports_dir=root / "reports", models_root=root / "models")
