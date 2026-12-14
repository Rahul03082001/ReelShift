"""Exact metrics, bootstrap, end-to-end baseline report and CLI guards."""

from __future__ import annotations

import json
import math

import numpy as np
import pytest

from reelshift.cli import main
from reelshift.evaluation.bootstrap import paired_bootstrap
from reelshift.evaluation.metrics import (
    DuplicateItemsError,
    coverage,
    head_items,
    hit_at_k,
    long_tail_share,
    ndcg_at_k,
    recall_at_k,
    slate_diversity,
)
from reelshift.evaluation.run_baselines import hand_check, run


def test_prompt_hand_check():
    targets, ranked = {"A", "B"}, ["C", "A", "D", "B"]
    assert recall_at_k(ranked, targets, 3) == 0.5
    assert hit_at_k(ranked, targets, 3) == 1.0
    assert ndcg_at_k(ranked, targets, 3) == pytest.approx(0.38685, abs=1e-5)
    assert hand_check()["passed"]


def test_misses_score_zero_and_duplicates_are_errors():
    assert ndcg_at_k(["X", "Y"], {"A"}, 10) == 0.0
    assert recall_at_k([], {"A"}, 10) == 0.0
    with pytest.raises(DuplicateItemsError):
        ndcg_at_k(["A", "A"], {"A"}, 10)
    with pytest.raises(ValueError):
        recall_at_k(["A"], set(), 10)


def test_ndcg_ideal_uses_min_k_targets():
    # 12 targets, perfect top 10 -> nDCG 1 (ideal is over min(10, 12) = 10 positions)
    targets = set(range(12))
    assert ndcg_at_k(list(range(10)), targets, 10) == pytest.approx(1.0)
    assert ndcg_at_k([1], {1, 2}, 10) == pytest.approx(1 / (1 + 1 / math.log2(3)))


def test_coverage_diversity_and_long_tail():
    genres = np.array([[1, 0], [0, 1], [1, 1], [0, 0]], dtype=float)
    assert slate_diversity([0, 1], genres) == pytest.approx(1.0)
    assert slate_diversity([0, 3], genres) is None  # only one valid genre vector
    assert coverage([[0, 1], [1, 2]], 4) == 0.75
    head = head_items(np.array([0, 1, 2, 3, 4]), 0.2)
    assert head.tolist() == [True, False, False, False, False]
    assert long_tail_share([[0, 1], [2, 3]], head) == 0.75


def test_paired_bootstrap_is_seeded_and_exact_on_ties():
    a = np.array([0.1, 0.5, 0.3, 0.0])
    assert paired_bootstrap(a, a, 200, 42)["ci95"] == [0.0, 0.0]
    b = a + 0.1
    r1, r2 = paired_bootstrap(a, b, 200, 42), paired_bootstrap(a, b, 200, 42)
    assert r1 == r2 and r1["abs_diff"] == pytest.approx(0.1)
    assert paired_bootstrap(np.zeros(3), np.ones(3), 10, 1)["relative_lift"] is None


def test_baseline_report_end_to_end_and_reproducible(demo, cfg, tmp_path):
    r1 = run(demo, cfg, "C", reports_dir=tmp_path / "r", local_dir=tmp_path / "l")
    r2 = run(demo, cfg, "C", reports_dir=tmp_path / "r2", local_dir=tmp_path / "l2")
    assert r1["label"].startswith("FIXTURE")
    assert r1["locked_test_opened"] is False
    d = r1["decisions"]
    assert d["evaluable_decisions"] + d["primary_zero_eligible_targets"] == \
        d["primary_decisions"]
    assert set(r1["leaderboard"]) == {"popularity", "content", "itemcf", "hybrid"}
    for m, s in r1["leaderboard"].items():
        for key in ("recall@100", "ndcg@10", "hit@10", "coverage@10"):
            assert 0.0 <= s[key] <= 1.0, (m, key)
        assert r2["leaderboard"][m] | {"mean_ms_per_decision": 0} == \
            s | {"mean_ms_per_decision": 0}, "metrics must be deterministic"
    assert r1["paired_bootstrap"] == r2["paired_bootstrap"]
    assert r1["cold_start"]["all_methods_identical_to_popularity"] is True
    written = json.loads((tmp_path / "r" / "fixture" / "baselines_C.json").read_text())
    assert written["leaderboard"] == r1["leaderboard"]
    per_decision = (tmp_path / "l" / "baselines_C" / "per_decision.jsonl").read_text()
    assert '"user"' not in per_decision  # no raw viewer IDs in archived records
    assert "FIXTURE" in (tmp_path / "r" / "fixture" / "baselines_C.md").read_text()


def test_cli_refuses_locked_window_and_missing_archive(capsys):
    with pytest.raises(SystemExit):
        main(["baselines", "--data", "fixture", "--window", "D"])
    assert main(["prepare", "--data", "ml-1m"]) == 2
    assert "Refusing to substitute fixture data" in capsys.readouterr().err
    assert main(["prepare", "--data", "ml-1m", "--archive", "/nonexistent/ml-1m.zip"]) == 2
