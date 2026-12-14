"""Hand-worked baseline values on fixtures/tiny, plus retrieval contract checks.

Tiny likes (rating >= 4): u1 {1,2}, u2 {1,2,3}, u3 {3,4}, u4 {1}; u4 rated 5 as 2.
Co-like counts: c11=3 c22=2 c33=2 c44=1 c55=0; c12=2 c13=1 c23=1 c34=1.
Shrunk cosine (shrinkage 10):
  s12 = 2/sqrt(3*2) * 2/12 = 0.1360828
  s13 = 1/sqrt(3*2) * 1/11 = 0.0371135
  s23 = 1/sqrt(2*2) * 1/11 = 0.0454545
  s34 = 1/sqrt(2*1) * 1/11 = 0.0642824
"""

from __future__ import annotations

import numpy as np
import pytest

from reelshift.baselines.base import rank_eligible
from reelshift.baselines.registry import fit_baselines, fit_catalog
from reelshift.data.catalog import History, model_inputs


@pytest.fixture(scope="module")
def tiny_models(tiny, cfg):
    cat = fit_catalog(tiny, cfg)
    models, info = fit_baselines(tiny, cat, cfg)
    return cat, models, info


def ids(cat, idx):
    return [int(cat.item_ids[j]) for j in idx]


def test_popularity_counts_and_order(tiny_models):
    cat, models, _ = tiny_models
    assert cat.pop_count.tolist() == [3, 2, 2, 1, 0]
    rl = models["popularity"].recommend(np.array([], dtype=int), np.array([], dtype=int), 100)
    assert ids(cat, rl.idx) == [1, 2, 3, 4, 5]  # 2 before 3: tie broken by item ID


def test_itemcf_shrunk_cosine_matches_hand_values(tiny_models):
    cat, models, info = tiny_models
    S = models["itemcf"].S.toarray()
    expected = {(1, 2): 0.1360828, (1, 3): 0.0371135, (2, 3): 0.0454545, (3, 4): 0.0642824}
    for (a, b), v in expected.items():
        i, j = cat.idx(a), cat.idx(b)
        assert S[i, j] == pytest.approx(v, abs=1e-7)
        assert S[j, i] == pytest.approx(v, abs=1e-7)
    assert np.all(np.diag(S) == 0)
    assert S[cat.idx(5)].sum() == 0 and S[:, cat.idx(5)].sum() == 0  # zero support
    assert info["itemcf"]["items_with_no_likes"] == 1


def test_itemcf_recommendation_and_explanation(tiny_models):
    cat, models, _ = tiny_models
    liked, seen = model_inputs(cat, History.from_items([1]), 50)
    rl = models["itemcf"].recommend(liked, seen, 100)
    assert ids(cat, rl.idx) == [2, 3, 4, 5]
    assert rl.supported.tolist() == [True, True, False, False]
    assert rl.scores[0] == pytest.approx(0.1360828, abs=1e-7)
    assert models["itemcf"].explain(liked, int(rl.idx[0])) == "More like Solar Ferry (1986)"
    assert "backfill" in models["itemcf"].explain(liked, cat.idx(5))


def test_content_cosine(tiny_models):
    cat, models, _ = tiny_models
    assert cat.genre_vocab == ["Adventure", "Comedy", "Drama", "Romance", "Sci-Fi"]
    liked, seen = model_inputs(cat, History.from_items([1]), 50)
    rl = models["content"].recommend(liked, seen, 100)
    assert ids(cat, rl.idx) == [2, 3, 4, 5]
    assert rl.scores[0] == pytest.approx(1 / np.sqrt(2))
    assert rl.scores[1:].tolist() == [0.0, 0.0, 0.0]


def test_hybrid_reciprocal_rank_fusion(tiny_models):
    cat, models, _ = tiny_models
    liked, seen = model_inputs(cat, History.from_items([1]), 50)
    rl = models["hybrid"].recommend(liked, seen, 100)
    assert ids(cat, rl.idx) == [2, 3, 4, 5]
    assert rl.scores[:3] == pytest.approx([3 / 61, 1 / 62 + 1 / 62, 1 / 63])
    assert rl.provenance[0] == {"itemcf": 1, "content": 1, "popularity": 1}
    assert rl.provenance[3] == {} and not rl.supported[3]  # popularity backfill, flagged


def test_empty_history_falls_back_to_popularity(tiny_models):
    cat, models, _ = tiny_models
    empty = np.array([], dtype=np.int64)
    rl = models["hybrid"].recommend(empty, empty, 100)
    pop = models["popularity"].recommend(empty, empty, 100)
    assert rl.fallback and rl.idx.tolist() == pop.idx.tolist()
    for name in ("content", "itemcf"):
        assert models[name].recommend(empty, empty, 100).idx.tolist() == pop.idx.tolist()


def test_seen_items_never_returned_and_short_lists_are_honest(tiny_models):
    cat, models, _ = tiny_models
    liked, seen = model_inputs(cat, History.from_items([1, 2], seen_extra=[3, 4]), 50)
    for name, m in models.items():
        rl = m.recommend(liked, seen, 100)
        assert ids(cat, rl.idx) == [5], name
    everything = model_inputs(cat, History.from_items([1, 2, 3, 4, 5]), 50)
    for name, m in models.items():
        assert len(m.recommend(*everything, 100)) == 0, name


def test_rank_eligible_matches_brute_force():
    rng = np.random.default_rng(42)
    for _ in range(50):
        n = int(rng.integers(1, 60))
        scores = rng.integers(0, 4, n).astype(float)  # plenty of ties
        tiebreak = rng.permutation(n)
        exclude = rng.choice(n, size=int(rng.integers(0, n)), replace=False)
        k = int(rng.integers(1, 70))
        got = rank_eligible(scores, exclude, tiebreak, k).tolist()
        brute = sorted((j for j in range(n) if j not in set(exclude.tolist())),
                       key=lambda j: (-scores[j], tiebreak[j]))[:k]
        assert got == brute


def test_non_finite_scores_are_rejected():
    with pytest.raises(ValueError):
        rank_eligible(np.array([1.0, np.nan]), np.array([], dtype=int), np.array([0, 1]), 2)


def test_disjoint_histories_give_distinct_feeds_and_are_deterministic(demo, cfg):
    from reelshift.serving.demo import load_profiles

    cat = fit_catalog(demo, cfg)
    models, _ = fit_baselines(demo, cat, cfg)
    prof = load_profiles()
    feeds = {}
    for key in ("nova", "juno"):
        inputs = model_inputs(cat, History.from_items(prof[key]["likes"]), 50)
        a = models["hybrid"].recommend(*inputs, cfg.budget)
        b = models["hybrid"].recommend(*inputs, cfg.budget)
        assert a.idx.tolist() == b.idx.tolist()
        assert np.all(np.isfinite(a.scores))
        feeds[key] = set(a.top(cfg.k).tolist())
    assert feeds["nova"] != feeds["juno"]
