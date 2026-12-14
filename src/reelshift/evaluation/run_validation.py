"""Milestone 3 validation on window C: ranker vs references, ablations, taste-shift slice.

Every system is scored on the same evaluable C decisions. Systems that reorder the tower's
pool must keep each decision's Recall@100 identical to the tower's; this is asserted.
"""

from __future__ import annotations

import time
from pathlib import Path

import numpy as np

from reelshift.baselines.hybrid import Hybrid
from reelshift.config import REPORTS_DIR, Config, code_revision, seed_everything, write_json
from reelshift.data.prepare import Prepared
from reelshift.evaluation.bootstrap import paired_bootstrap
from reelshift.evaluation.examples import BUCKETS, build_decisions
from reelshift.evaluation.run_baselines import (
    _evaluate,
    _slice_bootstrap,
    _summary,
    hand_check,
    hardware,
)
from reelshift.evaluation.run_retrieval import _boot, _select
from reelshift.ranking.features import FEATURES, rrf_scores
from reelshift.ranking.ranker import (
    PoolReranker,
    build_sources,
    ensemble_scorer,
    load_ranker,
    taste_shift_tvd,
)
from reelshift.retrieval.train import models_dir

# Every executed system is a selection candidate, simplest first. An ablated ranker is
# simpler than the full one: no_cf drops a whole serving-time source, no_recent drops the
# recent-history pool and feature.
SIMPLICITY = ["popularity", "itemcf", "tower_long_only", "tower", "pool_popularity",
              "pool_rrf", "ranker_no_cf", "ranker_no_recent", "ranker"]
POOL_T = ["tower", "pool_popularity", "pool_rrf", "ranker", "ranker_no_cf"]
POOL_L = ["tower_long_only", "ranker_no_recent"]


class EvaluatorError(AssertionError):
    pass


def _profile(rows: list[dict]) -> dict:
    if not rows:
        return {"decisions": 0}
    return {
        "decisions": len(rows),
        "by_prior_positives": {b: n for b in BUCKETS
                               if (n := sum(1 for d in rows if d["bucket"] == b))},
        "mean_targets": round(float(np.mean([d["n_targets"] for d in rows])), 3),
        "mean_target_popularity_percentile": round(float(np.mean(
            [d["target_pop_percentile"] for d in rows])), 4),
        "mean_target_head_share": round(float(np.mean(
            [d["target_head_share"] for d in rows])), 4),
    }


def _win_loss(per, dmeta, a: str, b: str) -> dict:
    ha = np.asarray(per[a]["hit@10"], dtype=bool)
    hb = np.asarray(per[b]["hit@10"], dtype=bool)
    return {f"wins (only {b} hits@10)": _profile([d for d, w in zip(
                dmeta, hb & ~ha, strict=True) if w]),
            f"losses (only {a} hits@10)": _profile([d for d, w in zip(
                dmeta, ha & ~hb, strict=True) if w]),
            "note": "Aggregates only. Popularity percentile 0 = most popular title."}


def build_systems(p: Prepared, cfg: Config, root: Path, extended: bool = False):
    """Every system validation scores, loaded from `root`. Shared with the locked test.

    `extended` adds the Milestone 1-2 references (content, hybrid, fused retrieval) so the
    locked-test table covers every executed system; validation keeps its M3 set.
    """
    variants = cfg.ranker["variants"]
    catalog, src_t, base = build_sources(p, cfg, "tower", root)
    _, src_l, _ = build_sources(p, cfg, "tower_long_only", root)
    rankers = {}
    for name, (pool, fset) in variants.items():
        src = src_t if pool == "tower" else src_l
        booster, meta = load_ranker(root / name, src.tower.bundle.meta["bundle_id"])
        rankers[name] = (booster, fset, meta, src)
    col_pop = FEATURES.index("log_pop")
    models = {
        "popularity": base["popularity"], "itemcf": base["itemcf"],
        "tower": src_t.tower, "tower_long_only": src_l.tower,
        "pool_popularity": PoolReranker(src_t, "pool_popularity",
                                        lambda X: X[:, col_pop], cfg.budget),
        "pool_rrf": PoolReranker(src_t, "pool_rrf",
                                 lambda X: rrf_scores(X, cfg.budget, cfg.rrf_k), cfg.budget),
    }
    for name, (booster, fset, _, src) in rankers.items():
        models[name] = PoolReranker(src, name, ensemble_scorer(booster, fset), cfg.budget)
    if extended:
        fused = Hybrid(catalog, {"tower": src_t.tower, "itemcf": base["itemcf"],
                                 "content": base["content"], "popularity": base["popularity"]},
                       {"tower": 1.0, "itemcf": 1.0, "content": 1.0, "popularity": 1.0},
                       cfg.rrf_k)
        fused.name = "fused"
        models = {"popularity": models["popularity"], "content": base["content"],
                  "itemcf": models["itemcf"], "hybrid": base["hybrid"],
                  **{k: v for k, v in models.items() if k not in ("popularity", "itemcf")},
                  "fused": fused}
    return catalog, models, rankers


def check_recall_invariance(per) -> None:
    """Reordering a fixed pool cannot change Recall@100. If it does, the evaluator is wrong."""
    for group in (POOL_T, POOL_L):
        ref = np.asarray(per[group[0]]["recall@100"])
        for m in group[1:]:
            if not np.array_equal(ref, np.asarray(per[m]["recall@100"])):
                raise EvaluatorError(f"{m}: Recall@100 differs from {group[0]} on the same pool")


def taste_shift_slices(per, ev, catalog, cfg: Config, rankers) -> dict:
    """Taste-shift slice: threshold set on B (stored with the ranker), frozen here."""
    ts_cfg = cfg.taste_shift
    thr = rankers["ranker"][2]["taste_shift"]["threshold"]
    tvd = [taste_shift_tvd(d.history, catalog, ts_cfg["min_positives"], ts_cfg["recent"])
           for d in ev]
    slice_of = ["undefined (<{} positives)".format(ts_cfg["min_positives"]) if v is None
                else ("shift" if v >= thr else "stable") for v in tvd]
    taste = {"threshold_from_B": thr, "rule": rankers["ranker"][2]["taste_shift"]["rule"],
             "slices": {}}
    for sl in sorted(set(slice_of)):
        mask = np.array([s == sl for s in slice_of])
        entry = {"decisions": int(mask.sum()),
                 "ndcg@10": {m: round(float(np.asarray(per[m]["ndcg@10"])[mask].mean()), 6)
                             for m in ("popularity", "tower_long_only", "tower",
                                       "ranker_no_recent", "ranker")}}
        if mask.sum() >= 2:
            entry["paired"] = [
                {"baseline": a, "other": b, **paired_bootstrap(
                    np.asarray(per[a]["ndcg@10"])[mask], np.asarray(per[b]["ndcg@10"])[mask],
                    cfg.bootstrap_resamples, cfg.seed)}
                for a, b in (("tower_long_only", "tower"), ("ranker_no_recent", "ranker"),
                             ("popularity", "ranker"))]
        taste["slices"][sl] = entry
    return taste


def run(p: Prepared, cfg: Config, window: str = "C", reports_dir: Path | None = None,
        models_root: Path | None = None) -> dict:
    if window != "C":
        raise ValueError("Milestone 3 validates on window C only; D stays locked")
    seeds = seed_everything(cfg.seed)
    started = time.perf_counter()
    root = models_root or models_dir(p.dataset_id)
    catalog, models, rankers = build_systems(p, cfg, root)

    ds = build_decisions(p, catalog, cfg, window)
    ev = ds.evaluable
    per, slates, _, timing, head, dmeta = _evaluate(models, ev, catalog, cfg, False)

    check_recall_invariance(per)

    leaderboard = _summary(per, slates, catalog, head, timing, len(ev))
    pairs = [("popularity", "ranker"), ("tower", "ranker"), ("pool_rrf", "ranker"),
             ("pool_popularity", "ranker"), ("itemcf", "ranker"),
             ("popularity", "pool_popularity"), ("tower", "pool_rrf"),
             ("popularity", "ranker_no_cf"), ("popularity", "ranker_no_recent"),
             ("ranker_no_cf", "ranker"), ("ranker_no_recent", "ranker"),
             ("ranker_no_cf", "ranker_no_recent"),
             ("tower_long_only", "tower")]

    taste = taste_shift_slices(per, ev, catalog, cfg, rankers)

    selection = _select(per, leaderboard, cfg, SIMPLICITY)
    if selection["recommended"] != "popularity":
        # "Indistinguishable from the best" does not chain: state the recommendation's own
        # difference from the strongest simple baseline so nobody has to infer it.
        selection["recommended_vs_popularity"] = _boot(per, "popularity",
                                                       selection["recommended"], cfg)
    report = {
        "label": ("FIXTURE (synthetic) - pipeline check only, NOT a research result"
                  if p.is_fixture else "MovieLens 1M - validation window C (offline, "
                  "predictive)"),
        "dataset": p.dataset_id, "window": window, "locked_test_opened": False,
        "code_revision": code_revision(), "config_digest": cfg.digest(), "seeds": seeds,
        "hardware": hardware(), "metric_hand_check": hand_check(),
        "data": {"input_events_sha256": p.manifest["input_events_sha256"],
                 "cutoffs_utc": p.manifest["cutoffs_utc"], "catalog_size": catalog.n_items},
        "counts": {**{k: ds.log[k] for k in ("window_users", "primary_decisions",
                                             "evaluable_decisions",
                                             "primary_zero_eligible_targets",
                                             "cold_decisions", "targets_total")},
                   "evaluable_by_prior_positives": ds.log["evaluable_by_prior_positives"]},
        "protocol": {"candidate_budget": cfg.budget, "k": cfg.k, "decisions": len(ev),
                     "pool": "two-tower top 100 (D39); rerankers only reorder it",
                     "recall@100_invariance_checked": POOL_T + POOL_L},
        "rankers": {n: {"bundle_id": m["bundle_id"], "pool": m["pool_variant"],
                        "pool_bundle_id": m["pool_bundle_id"],
                        **{k: m["training"][k] for k in (
                            "feature_set", "b_decisions", "groups_all_identical_labels",
                            "fit_groups", "early_stop_groups", "refit_groups",
                            "chosen_rounds", "best_es_ndcg@10", "feature_gain")}}
                    for n, (_, _, m, _) in rankers.items()},
        "leaderboard": leaderboard,
        "paired_bootstrap": [_boot(per, a, b, cfg) for a, b in pairs],
        "slice_bootstrap": _slice_bootstrap(per, cfg, [("popularity", "ranker"),
                                                       ("popularity", "ranker_no_cf"),
                                                       ("tower", "ranker")]),
        "taste_shift": taste,
        "win_loss_vs_popularity": _win_loss(per, dmeta, "popularity", "ranker"),
        "ranker_miss_breakdown": {
            "candidate_miss_rate": leaderboard["ranker"]["candidate_miss_rate"],
            "ranking_miss_rate": leaderboard["ranker"]["ranking_miss_rate"],
            "tower_ranking_miss_rate": leaderboard["tower"]["ranking_miss_rate"]},
        "selection": selection,
        "seconds_total": round(time.perf_counter() - started, 2),
    }
    out = (reports_dir or REPORTS_DIR) / p.dataset_id
    write_json(out / f"validation_{window}.json", report)
    (out / f"validation_{window}.md").write_text(render_markdown(report))
    return report


def render_markdown(r: dict) -> str:
    f = lambda x: "n/a" if x is None else f"{x:.4f}"  # noqa: E731
    c = r["counts"]
    L = [f"# Validation (Milestone 3): {r['dataset']}, window {r['window']}", "",
         f"> **{r['label']}**", "",
         f"- Code `{r['code_revision']}` · config `{r['config_digest']}` · seed "
         f"{r['seeds']['numpy']} · locked test opened: **{r['locked_test_opened']}**",
         f"- Hardware: {r['hardware'].get('cpu')}, {r['hardware']['cpu_count']} cores",
         f"- Candidate pool: {r['protocol']['pool']} · budget "
         f"{r['protocol']['candidate_budget']} · k = {r['protocol']['k']}",
         f"- Recall@100 invariance asserted for: "
         f"{', '.join(r['protocol']['recall@100_invariance_checked'])}", "",
         "## Raw counts (window C)", ""]
    for k, v in c.items():
        L.append(f"- {k.replace('_', ' ')}: {v}")
    L += ["", "## Rankers (fit on window B only)", "",
          "| Ranker | Pool | Features | B decisions | All-identical-label groups | Fit / ES / "
          "refit groups | Rounds | B-ES nDCG@10 | Bundle |",
          "|---|---|---|---:|---:|---|---:|---:|---|"]
    for n, m in r["rankers"].items():
        L.append(f"| {n} | {m['pool']} | {m['feature_set']} | {m['b_decisions']} | "
                 f"{m['groups_all_identical_labels']} | {m['fit_groups']} / "
                 f"{m['early_stop_groups']} / {m['refit_groups']} | {m['chosen_rounds']} | "
                 f"{m['best_es_ndcg@10']:.4f} | `{m['bundle_id']}` |")
    top = list(r["rankers"]["ranker"]["feature_gain"].items())[:8]
    L.append("")
    L.append("Main ranker feature gain (top 8): " + ", ".join(f"{k} {v:.1f}" for k, v in top))
    L += ["", f"## Leaderboard (n = {r['protocol']['decisions']}, same decisions for every "
          "system)", "",
          "| System | Recall@100 | nDCG@10 | HitRate@10 | Coverage@10 | Diversity@10 | "
          "Long-tail@10 | Candidate miss | Ranking miss | ms/decision |",
          "|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|"]
    for m, s in r["leaderboard"].items():
        L.append(f"| {m} | {f(s['recall@100'])} | {f(s['ndcg@10'])} | {f(s['hit@10'])} | "
                 f"{f(s['coverage@10'])} | {f(s['diversity@10'])} | "
                 f"{f(s['long_tail_share@10'])} | {f(s['candidate_miss_rate'])} | "
                 f"{f(s['ranking_miss_rate'])} | {s['mean_ms_per_decision']:.2f} |")
    L += ["", "## Paired bootstrap, nDCG@10 (viewers resampled, 95% CI)", "",
          "| Baseline → Other | Baseline | Other | Abs. diff | 95% CI | Relative |",
          "|---|---:|---:|---:|---|---:|"]
    for b in r["paired_bootstrap"]:
        rel = "n/a" if b["relative_lift"] is None else f"{100 * b['relative_lift']:+.1f}%"
        L.append(f"| {b['baseline']} → {b['other']} | {b['baseline_mean']:.4f} | "
                 f"{b['other_mean']:.4f} | {b['abs_diff']:+.4f} | "
                 f"[{b['ci95'][0]:+.4f}, {b['ci95'][1]:+.4f}] | {rel} |")
    L += ["", "## By viewers' prior likes (paired nDCG@10 difference)", "",
          "| Slice | Baseline → Other | n | Abs. diff | 95% CI |", "|---|---|---:|---:|---|"]
    for b in r["slice_bootstrap"]:
        L.append(f"| {b['slice']} | {b['baseline']} → {b['other']} | {b['n']} | "
                 f"{b['abs_diff']:+.4f} | [{b['ci95'][0]:+.4f}, {b['ci95'][1]:+.4f}] |")
    t = r["taste_shift"]
    L += ["", "## Taste-shift slice (behavioural proxy; threshold set on B, frozen)", "",
          f"- Rule: {t['rule']}", f"- Threshold from B: {t['threshold_from_B']}", "",
          "| Slice | n | popularity | tower_long_only | tower | ranker_no_recent | ranker |",
          "|---|---:|---:|---:|---:|---:|---:|"]
    for sl, e in t["slices"].items():
        v = e["ndcg@10"]
        L.append(f"| {sl} | {e['decisions']} | {v['popularity']:.4f} | "
                 f"{v['tower_long_only']:.4f} | {v['tower']:.4f} | "
                 f"{v['ranker_no_recent']:.4f} | {v['ranker']:.4f} |")
    L += ["", "| Slice | Baseline → Other | n | Abs. diff | 95% CI |", "|---|---|---:|---:|---|"]
    for sl, e in t["slices"].items():
        for b in e.get("paired", []):
            L.append(f"| {sl} | {b['baseline']} → {b['other']} | {b['n']} | "
                     f"{b['abs_diff']:+.4f} | [{b['ci95'][0]:+.4f}, {b['ci95'][1]:+.4f}] |")
    w = r["win_loss_vs_popularity"]
    L += ["", "## One win and one loss vs popularity (aggregate only)", ""]
    for k, v in w.items():
        L.append(f"- {k}: {v}")
    s = r["selection"]
    L += ["", "## Selection (window C only)", "", f"- Rule: {s['rule']}",
          f"- Simplicity order: {', '.join(SIMPLICITY)}",
          f"- Best on C: **{s['best_on_C']}** · Recommended: **{s['recommended']}**",
          f"- Reason: {s['reason']}"]
    if "recommended_vs_popularity" in s:
        b = s["recommended_vs_popularity"]
        L.append(f"- Caveat: {b['other']} vs popularity, nDCG@10 {b['abs_diff']:+.4f} "
                 f"(95% CI [{b['ci95'][0]:+.4f}, {b['ci95'][1]:+.4f}]). The rule compares "
                 "each simpler system with the best one only, so this is reported separately.")
    L.append("")
    return "\n".join(L)
