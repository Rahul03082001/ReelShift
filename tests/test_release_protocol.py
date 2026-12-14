"""Milestone 5: freeze before D, a locked test that runs once, and the summary report."""

from __future__ import annotations

import dataclasses
import json
import shutil

import pytest

from reelshift.config import REPORTS_DIR
from reelshift.evaluation import locked
from reelshift.evaluation.final_report import build
from reelshift.evaluation.locked import COMPARATORS, LockedTestError, final_test, freeze


@pytest.fixture
def setup(demo, trained_models, tmp_path):
    """Fresh reports/local dirs with a current window-C selection; nothing frozen yet."""
    from reelshift.evaluation.run_validation import run

    q, root, _ = trained_models
    reports, local = tmp_path / "reports", tmp_path / "local"
    run(demo, q, "C", reports_dir=reports, models_root=root / "models")
    kw = {"reports_dir": reports, "local_root": local}
    return q, root, reports, local, kw


def _freeze(demo, setup):
    q, root, reports, local, kw = setup
    return freeze(demo, q, models_root=root / "models", **kw)


def _attempts(local):
    f = local / "fixture" / "frozen" / "final_test_attempts.json"
    return json.loads(f.read_text()) if f.is_file() else []


def test_final_test_needs_confirmation_and_a_freeze(demo, setup):
    q, _, _, local, kw = setup
    with pytest.raises(LockedTestError, match="explicit confirmation"):
        final_test(demo, q, confirm=False, **kw)
    with pytest.raises(LockedTestError, match="nothing is frozen"):
        final_test(demo, q, confirm=True, **kw)
    assert _attempts(local) == []


def test_freeze_requires_a_current_selection(demo, setup):
    q, root, reports, _, kw = setup
    v = reports / "fixture" / "validation_C.json"
    r = json.loads(v.read_text())
    v.write_text(json.dumps({**r, "code_revision": "src-older"}))
    with pytest.raises(LockedTestError, match="Re-run make validate"):
        _freeze(demo, setup)
    v.unlink()
    with pytest.raises(LockedTestError, match="run make validate"):
        _freeze(demo, setup)


def test_freeze_never_reads_window_d(demo, setup, monkeypatch):
    def spy(*a, **k):
        raise AssertionError("freeze built decisions")
    monkeypatch.setattr(locked, "build_decisions", spy)
    m = _freeze(demo, setup)
    assert m["comparators"] == COMPARATORS and m["planned_comparisons"][0] == [
        "popularity", m["champion"]]
    public = json.loads((setup[2] / "fixture" / "frozen_manifest.json").read_text())
    assert "files" not in public and public["manifest_sha256"] == m["manifest_sha256"]
    with pytest.raises(LockedTestError, match="already frozen"):
        _freeze(demo, setup)


def test_locked_test_runs_once_then_only_as_a_labelled_rerun(demo, setup):
    q, root, reports, local, kw = setup
    m = _freeze(demo, setup)
    r = final_test(demo, q, confirm=True, **kw)
    assert r["locked_test_opened"] and not r["forced_rerun"]
    assert list(r["leaderboard"]) == COMPARATORS
    assert r["primary"]["baseline"] == "popularity" and r["primary"]["other"] == m["champion"]
    assert r["leaderboard"]["ranker"]["recall@100"] == r["leaderboard"]["tower"]["recall@100"]
    assert len({s["decisions"] for s in r["leaderboard"].values()}) == 1
    assert [a["status"] for a in _attempts(local)] == ["completed"]
    assert (reports / "fixture" / "final_test_D.md").read_text().startswith("# Locked test")
    assert (local / "fixture" / "frozen" / "final_test_D_records_attempt1.json").is_file()

    with pytest.raises(LockedTestError, match="must not be rerun"):
        final_test(demo, q, confirm=True, **kw)
    with pytest.raises(LockedTestError, match="must not be rerun"):
        final_test(demo, q, confirm=True, force_reason="   ", **kw)
    with pytest.raises(LockedTestError, match="already been opened"):
        freeze(demo, q, models_root=root / "models", force=True, **kw)

    r2 = final_test(demo, q, confirm=True, force_reason="evaluator bug fixed", **kw)
    assert r2["forced_rerun"] and r2["attempt"]["attempt"] == 2
    assert "FORCED RERUN" in (reports / "fixture" / "final_test_D.md").read_text()


def test_any_change_since_freeze_refuses_before_opening(demo, setup, monkeypatch):
    q, root, reports, local, kw = setup
    _freeze(demo, setup)
    fdir = local / "fixture" / "frozen"
    target = next(p for p in sorted((fdir / "models").rglob("*")) if p.is_file())
    original = target.read_bytes()
    target.write_bytes(original + b" ")
    with pytest.raises(LockedTestError, match="frozen file changed"):
        final_test(demo, q, confirm=True, **kw)
    target.write_bytes(original)
    (fdir / "models" / "tower" / "extra.bin").write_bytes(b"x")
    with pytest.raises(LockedTestError, match="unexpected files"):
        final_test(demo, q, confirm=True, **kw)
    (fdir / "models" / "tower" / "extra.bin").unlink()
    other = dataclasses.replace(q, raw={**q.raw, "seed": 7})
    with pytest.raises(LockedTestError, match="config changed"):
        final_test(demo, other, confirm=True, **kw)
    monkeypatch.setattr(locked, "code_revision", lambda: "src-edited")
    with pytest.raises(LockedTestError, match="code changed"):
        final_test(demo, q, confirm=True, **kw)
    assert _attempts(local) == []


def test_a_crash_after_opening_still_counts(demo, setup, monkeypatch):
    q, _, _, local, kw = setup
    _freeze(demo, setup)

    def boom(*a, **k):
        raise RuntimeError("crashed while reading D")
    monkeypatch.setattr(locked, "build_decisions", boom)
    with pytest.raises(RuntimeError):
        final_test(demo, q, confirm=True, **kw)
    assert [a["status"] for a in _attempts(local)] == ["opened"]
    monkeypatch.undo()
    with pytest.raises(LockedTestError, match="status opened"):
        final_test(demo, q, confirm=True, **kw)


def test_report_is_validation_only_until_d_is_opened(demo, setup):
    q, root, reports, local, kw = setup
    for name in ("baselines_C", "retrieval_C"):      # aggregate fixture reports
        shutil.copy(REPORTS_DIR / "fixture" / f"{name}.json", reports / "fixture")
    m = build("fixture", reports)
    assert not m["locked_test_opened"] and m["locked_test_D"] is None
    md = (reports / "fixture" / "evaluation.md").read_text()
    assert "validation-only" in md and "Not opened" in md and "FIXTURE" in md
    assert {"popularity", "content", "hybrid", "fused", "ranker"} <= set(
        m["validation_C"]["systems"])

    _freeze(demo, setup)
    final_test(demo, q, confirm=True, **kw)
    m = build("fixture", reports)
    assert m["locked_test_opened"] and m["locked_test_D"]["primary"]["baseline"] == "popularity"
    assert "**Primary:" in (reports / "fixture" / "evaluation.md").read_text()


def test_freeze_records_whether_the_served_release_is_the_champion(demo, setup):
    from reelshift.serving.release import create_release

    q, root, reports, local, kw = setup
    served_q = dataclasses.replace(q, serving={**q.serving, "ranker_variant": "ranker_no_cf"})
    meta = create_release(demo, served_q, root / "models", local / "fixture" / "releases")
    (local / "fixture" / "releases" / "CURRENT").write_text(meta["release_id"])
    m = _freeze(demo, setup)
    assert m["served_release"]["ranker_bundle"] == m["bundles"]["ranker_no_cf"]
    assert m["served_release"]["tower_bundle"] == m["bundles"]["tower"]
    assert m["served_matches_champion"] == (m["champion"] == "ranker_no_cf")
