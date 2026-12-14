"""Two-tower: padding, masking, train/serve parity, learning, export/load, exact retrieval."""

from __future__ import annotations

import dataclasses

import numpy as np
import pytest
import torch

from reelshift.baselines.registry import fit_catalog
from reelshift.data.catalog import History, history_from_state, user_context
from reelshift.retrieval.bundle import BundleError, TowerRetriever, load_bundle
from reelshift.retrieval.features import build_rows, encode_contexts, negative_mask
from reelshift.retrieval.model import TwoTower, in_batch_loss
from reelshift.retrieval.train import set_determinism, train_variant


@pytest.fixture(scope="module")
def fx(demo, cfg):
    cat = fit_catalog(demo, cfg)
    return cat, build_rows(demo, cat, cfg)


@pytest.fixture(scope="module")
def quick_cfg(cfg):
    return dataclasses.replace(cfg, tower={**cfg.tower, "max_epochs": 2, "holdout_rows": 300})


@pytest.fixture(scope="module")
def bundle(demo, quick_cfg, fx, tmp_path_factory):
    cat, tr = fx
    out = tmp_path_factory.mktemp("models") / "tower"
    b, summary = train_variant(demo, quick_cfg, "tower", True, True, 42, tr, cat, out)
    return b, summary, out


def test_padding_does_not_change_user_vectors(fx, cfg):
    cat, tr = fx
    torch.manual_seed(0)
    model = TwoTower(cat.genres).eval()
    ctxs = [tr.context(i, 50) for i in range(0, 400, 7)]
    a = encode_contexts(ctxs, cat.genres, 50, 5)
    b = encode_contexts(ctxs, cat.genres, 90, 5)  # 40 extra padding slots per history
    assert (b["hist"][:, 50:] == 0).all()
    with torch.no_grad():
        torch.testing.assert_close(model.user_from(a), model.user_from(b), rtol=0, atol=1e-6)
    assert torch.all(model.id_emb.weight[0] == 0) and torch.all(model.id_emb.weight[1] == 0)


def test_negative_mask_rules(fx):
    cat, tr = fx
    i = next(k for k in range(tr.n_rows) if tr.row_pos_end[k] >= 2)
    j = next(k for k in range(tr.n_rows) if tr.row_user[k] != tr.row_user[i])
    rows = np.array([i, j, j])
    known = int(tr.prior_positives(i)[0])
    targets = np.array([int(tr.group(i)[0]), known, known])
    mask, stats = negative_mask(tr, rows, targets, cat.n_items)
    assert not mask.diagonal().any(), "the positive is never masked"
    assert mask[0, 1] and mask[0, 2], "an item row i already liked is not a negative for i"
    assert mask[1, 2] and mask[2, 1], "duplicate targets are not negatives for each other"
    late = int(np.argmax(tr.first_ts))
    rows2 = np.array([0, 1])
    m2, _ = negative_mask(tr, rows2, np.array([int(tr.group(0)[0]), late]), cat.n_items)
    assert tr.first_ts[late] > tr.row_ts[0], "fixture must contain a not-yet-rated item"
    assert m2[0, 1], "an item nobody had rated yet is not a negative"


def test_train_serve_parity(demo, cfg, fx):
    """A training row's context equals the serving context built from History."""
    cat, tr = fx
    rng = np.random.default_rng(0)
    for i in rng.choice(tr.n_rows, size=300, replace=False):
        u_ext = np.unique(demo.user[demo.ts < demo.cutoffs[0]])[tr.row_user[i]]
        t = tr.row_ts[i]
        m = (demo.user == u_ext) & (demo.ts < t)
        latest = {int(it): (float(r), int(ts)) for it, r, ts in
                  zip(demo.item[m], demo.rating[m], demo.ts[m], strict=True)}
        hist = history_from_state(latest, int(t), cfg.positive_threshold, cfg.low_rating_max)
        assert hist.max_ts is None or hist.max_ts < t
        serve = user_context(cat, hist, cfg.max_history_positives)
        train = tr.context(i, cfg.max_history_positives)
        assert serve.liked.tolist() == train.liked.tolist()
        assert sorted(serve.disliked.tolist()) == sorted(train.disliked.tolist())
        assert (serve.n_rated, serve.n_pos) == (train.n_rated, train.n_pos)
        a = encode_contexts([serve], cat.genres, 50, 5)
        b = encode_contexts([train], cat.genres, 50, 5)
        for k in a:
            assert torch.equal(a[k], b[k]), k
        assert not set(tr.group(i).tolist()) & set(tr.prior_seen(i).tolist())


def test_rows_ignore_everything_after_t0(demo, cfg, fx):
    cat, tr = fx
    assert tr.row_ts.max() < demo.cutoffs[0]
    rating = demo.rating.copy()
    later = demo.ts >= demo.cutoffs[0]
    rating[later] = 6 - rating[later]
    p2 = dataclasses.replace(demo, rating=rating)
    tr2 = build_rows(p2, cat, cfg)
    for f in ("row_ts", "row_pos_end", "grp_items", "pos_items", "low_items"):
        assert np.array_equal(getattr(tr, f), getattr(tr2, f)), f


def test_tiny_overfit_finite_gradients(fx, cfg):
    cat, tr = fx
    set_determinism(42, 2)
    model = TwoTower(cat.genres)
    opt = torch.optim.AdamW(model.parameters(), lr=0.01)
    rows = np.arange(64)
    targets = tr.grp_items[tr.grp_off[rows]]
    mask = torch.from_numpy(negative_mask(tr, rows, targets, cat.n_items)[0])
    feats = encode_contexts([tr.context(i, 50) for i in rows], cat.genres, 50, 5)
    losses = []
    for _ in range(150):
        loss = in_batch_loss(model.user_from(feats), model.item_vec(torch.from_numpy(targets + 2)),
                             mask, 0.1)
        opt.zero_grad()
        loss.backward()
        assert all(torch.isfinite(p.grad).all() for p in model.parameters() if p.grad is not None)
        opt.step()
        losses.append(float(loss.detach()))
    assert losses[-1] < 0.25 * losses[0]


def test_export_load_parity_and_exact_retrieval(bundle, fx, cfg):
    cat, _ = fx
    b, summary, out = bundle
    loaded = load_bundle(out, cat)
    with torch.no_grad():
        direct = b.model.all_item_vecs().numpy()
    np.testing.assert_allclose(loaded.item_matrix, direct, atol=1e-6)
    rec = TowerRetriever(cat, loaded)
    hist = History.from_items([int(x) for x in cat.item_ids[[3, 10, 25, 40]]],
                              disliked=[int(cat.item_ids[60])])
    ctx = user_context(cat, hist, 50)
    rl = rec.recommend(ctx.liked, ctx.seen, 20, ctx)
    u = rec.user_vector(ctx)
    brute = sorted((j for j in range(cat.n_items) if j not in set(ctx.seen.tolist())),
                   key=lambda j: (-float(np.dot(loaded.item_matrix[j].astype(np.float64),
                                                u.astype(np.float64))), cat.tiebreak[j]))[:20]
    assert rl.idx.tolist() == brute
    assert not set(rl.idx.tolist()) & set(ctx.seen.tolist())
    assert summary["chosen_epochs"] >= 1 and summary["parameters"] == b.model.n_params()


def test_bundle_integrity_checks(bundle, fx, tiny, cfg):
    cat, _ = fx
    _, _, out = bundle
    with pytest.raises(BundleError, match="different catalog"):
        load_bundle(out, fit_catalog(tiny, cfg))
    m = out / "item_matrix.npy"
    original = m.read_bytes()
    try:
        m.write_bytes(original[:-4] + b"\x00\x00\x00\x00")
        with pytest.raises(BundleError, match="checksum"):
            load_bundle(out, cat)
    finally:
        m.write_bytes(original)
    load_bundle(out, cat)  # recovered


def test_training_is_deterministic(demo, quick_cfg, fx, tmp_path):
    cat, tr = fx
    cfg1 = dataclasses.replace(quick_cfg, tower={**quick_cfg.tower, "max_epochs": 1})
    a, _ = train_variant(demo, cfg1, "t", True, True, 42, tr, cat, tmp_path / "a")
    b, _ = train_variant(demo, cfg1, "t", True, True, 42, tr, cat, tmp_path / "b")
    assert np.array_equal(a.item_matrix, b.item_matrix)


def test_retrieve_eval_end_to_end(demo, quick_cfg, fx, tmp_path):
    from reelshift.evaluation.run_retrieval import run
    from reelshift.retrieval.train import variant_specs

    cat, tr = fx
    for name, rec, logq, seed in variant_specs(quick_cfg):
        train_variant(demo, quick_cfg, name, rec, logq, seed, tr, cat, tmp_path / "m" / name)
    r = run(demo, quick_cfg, "C", reports_dir=tmp_path / "r", models_root=tmp_path / "m")
    assert r["locked_test_opened"] is False
    assert {"tower", "tower_long_only", "fused", "itemcf", "popularity"} <= set(r["leaderboard"])
    n = {s["decisions"] for s in r["leaderboard"].values()}
    assert len(n) == 1, "every system must be scored on the same decisions"
    assert r["selection"]["recommended"] in r["leaderboard"]
    assert r["fusion"]["mean_union_size"] >= quick_cfg.budget
    assert (tmp_path / "r" / "fixture" / "retrieval_C.md").read_text().startswith("# Retrieval")
