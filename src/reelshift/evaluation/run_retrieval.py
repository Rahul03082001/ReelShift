"""Milestone 2 evaluation: two-tower variants and fused retrieval vs the baselines on C.

Every system sees the same decisions, the same catalog, the same 100-candidate budget and
the same exclusions. The selection rule uses window C only and prefers the simpler system
when the measured gain is not distinguishable from zero.
"""

from __future__ import annotations

import json
import time
from pathlib import Path

import numpy as np

from reelshift.baselines.hybrid import Hybrid
from reelshift.baselines.registry import fit_baselines, fit_catalog
from reelshift.config import REPORTS_DIR, Config, code_revision, seed_everything, write_json
from reelshift.data.prepare import Prepared
from reelshift.evaluation.bootstrap import paired_bootstrap
from reelshift.evaluation.examples import BUCKETS, build_decisions
from reelshift.evaluation.run_baselines import (
    _evaluate,
    _slice_bootstrap,
    _slices,
    _summary,
    hand_check,
    hardware,
)
from reelshift.retrieval.bundle import TowerRetriever, load_bundle
from reelshift.retrieval.train import models_dir, variant_specs

# Simplest first. Used by the selection rule.
SIMPLICITY = ["popularity", "content", "itemcf", "hybrid", "tower", "fused"]


def _boot(per, a, b, cfg, metric: str = "ndcg@10"):
    return {"baseline": a, "other": b, "metric": metric,
            **paired_bootstrap(per[a][metric], per[b][metric],
                               cfg.bootstrap_resamples, cfg.seed)}


def _hard_misses(per, dmeta, method: str, other: str) -> dict:
    """Aggregate-only profile of the decisions a method misses entirely."""
    miss = np.asarray(per[method]["candidate_miss"], dtype=bool)

    def profile(mask):
        rows = [d for d, m in zip(dmeta, mask, strict=True) if m]
        if not rows:
            return {"decisions": 0}
        buckets = {b: sum(1 for d in rows if d["bucket"] == b) for b in BUCKETS}
        buckets = {b: n for b, n in buckets.items() if n}
        return {
            "decisions": len(rows),
            "mean_targets": round(float(np.mean([d["n_targets"] for d in rows])), 3),
            "mean_target_popularity_percentile": round(float(np.mean(
                [d["target_pop_percentile"] for d in rows])), 4),
            "mean_target_head_share": round(float(np.mean(
                [d["target_head_share"] for d in rows])), 4),
            "by_prior_positives": buckets,
        }

    h_m = np.asarray(per[method]["hit@10"], dtype=bool)
    h_o = np.asarray(per[other]["hit@10"], dtype=bool)
    return {
        "method": method,
        "candidate_miss (no target in top 100)": profile(miss),
        "candidate_hit": profile(~miss),
        f"hit@10 crosstab vs {other}": {
            "both": int((h_m & h_o).sum()), f"{method}_only": int((h_m & ~h_o).sum()),
            f"{other}_only": int((~h_m & h_o).sum()), "neither": int((~h_m & ~h_o).sum()),
        },
        "note": "Popularity percentile 0 = most popular title. Aggregates only, no viewer data.",
    }


def _select(per, leaderboard, cfg, order: list[str] = SIMPLICITY) -> dict:
    present = [m for m in order if m in leaderboard]
    best = max(present, key=lambda m: (leaderboard[m]["ndcg@10"], -present.index(m)))
    chosen, why = best, f"{best} has the highest nDCG@10 on C"
    for simpler in present[:present.index(best)]:
        b = paired_bootstrap(per[simpler]["ndcg@10"], per[best]["ndcg@10"],
                             cfg.bootstrap_resamples, cfg.seed)
        if b["ci95"][0] <= 0:  # gain over the simpler system not distinguishable from 0
            chosen = simpler
            why = (f"{best} is best on C but its nDCG@10 gain over the simpler {simpler} "
                   f"({b['abs_diff']:+.4f}, 95% CI [{b['ci95'][0]:+.4f}, "
                   f"{b['ci95'][1]:+.4f}]) includes zero, so the simpler system is preferred")
            break
    return {"best_on_C": best, "recommended": chosen, "reason": why,
            "rule": "highest nDCG@10 on C; fall back to the simplest system whose paired "
                    "difference from the best has a 95% CI that includes zero"}


def run(p: Prepared, cfg: Config, window: str = "C", reports_dir: Path | None = None,
        models_root: Path | None = None) -> dict:
    if window != "C":
        raise ValueError("Milestone 2 reports validation window C only; D stays locked")
    seeds = seed_everything(cfg.seed)
    started = time.perf_counter()
    catalog = fit_catalog(p, cfg)
    models, fit_info = fit_baselines(p, catalog, cfg)
    root = models_root or models_dir(p.dataset_id)
    bundles = {}
    for name, *_ in variant_specs(cfg):
        b = load_bundle(root / name, catalog)
        if b.meta["input_events_sha256"] != p.manifest["input_events_sha256"]:
            raise RuntimeError(f"{name}: bundle trained on different data; retrain")
        bundles[name] = b
        models[name] = TowerRetriever(catalog, b, name)
    fused = Hybrid(catalog, {"tower": models["tower"], "itemcf": models["itemcf"],
                             "content": models["content"], "popularity": models["popularity"]},
                   {"tower": 1.0, "itemcf": 1.0, "content": 1.0, "popularity": 1.0},
                   cfg.rrf_k)
    fused.name = "fused"
    models["fused"] = fused

    ds = build_decisions(p, catalog, cfg, window)
    ev = ds.evaluable
    per, slates, _, timing, head, dmeta = _evaluate(models, ev, catalog, cfg, False)
    leaderboard = _summary(per, slates, catalog, head, timing, len(ev))
    pairs = [("popularity", "tower"), ("itemcf", "tower"), ("popularity", "fused"),
             ("itemcf", "fused"), ("tower", "fused"), ("tower_long_only", "tower"),
             ("tower_no_logq", "tower")]
    seed_names = [n for n in models if n.startswith("tower_seed")]
    pairs += [("tower", n) for n in seed_names]
    pairs = [(a, b) for a, b in pairs if a in models and b in models]
    fusion = {}
    if per["fused"].get("union_size"):
        fusion = {"mean_union_size": round(float(np.mean(per["fused"]["union_size"])), 2),
                  "mean_final_candidates_from_source": {
                      k[5:]: round(float(np.mean(v)), 2)
                      for k, v in per["fused"].items() if k.startswith("from:")}}
    training = None
    tpath = (reports_dir or REPORTS_DIR) / p.dataset_id / "tower_training.json"
    if tpath.is_file():
        t = json.loads(tpath.read_text())
        training = {n: {k: v[k] for k in ("chosen_epochs", "best_holdout_recall@100",
                                          "parameters", "runtime_seconds", "peak_rss_mb",
                                          "bundle_id", "index_bytes")}
                    for n, v in t["variants"].items()}
    report = {
        "label": ("FIXTURE (synthetic) - pipeline check only, NOT a research result"
                  if p.is_fixture else "MovieLens 1M - validation window C (offline, "
                  "predictive)"),
        "dataset": p.dataset_id, "window": window, "locked_test_opened": False,
        "code_revision": code_revision(), "config_digest": cfg.digest(), "seeds": seeds,
        "hardware": hardware(), "metric_hand_check": hand_check(),
        "data": {"input_events_sha256": p.manifest["input_events_sha256"],
                 "cutoffs_utc": p.manifest["cutoffs_utc"], "catalog_size": catalog.n_items},
        "protocol": {"candidate_budget": cfg.budget, "k": cfg.k,
                     "decisions": len(ev), "same_decisions_for_every_system": True,
                     "retrieval": "exact dot product over the full catalog, seen masked first"},
        "bundles": {n: {"bundle_id": b.meta["bundle_id"], "seed": b.meta["seed"],
                        "use_recent": b.meta["model"]["use_recent"],
                        "logq_correction": b.meta["model"]["logq_correction"],
                        "chosen_epochs": b.meta["training"]["chosen_epochs"]}
                    for n, b in bundles.items()},
        "training": training,
        "leaderboard": leaderboard,
        "paired_bootstrap": [_boot(per, a, b, cfg) for a, b in pairs],
        "paired_bootstrap_recall@100": [_boot(per, a, b, cfg, "recall@100") for a, b in pairs
                                        if a in ("popularity", "itemcf", "tower")
                                        and b in ("tower", "fused")],
        "slices_by_prior_positives": _slices(per),
        "slice_bootstrap": _slice_bootstrap(per, cfg, [(a, b) for a, b in (
            ("popularity", "tower"), ("itemcf", "tower"), ("popularity", "fused"))
            if a in models and b in models]),
        "fusion": fusion,
        "hard_misses": _hard_misses(per, dmeta, "tower", "itemcf"),
        "selection": _select(per, leaderboard, cfg),
        "seconds_total": round(time.perf_counter() - started, 2),
    }
    out = (reports_dir or REPORTS_DIR) / p.dataset_id
    write_json(out / f"retrieval_{window}.json", report)
    (out / f"retrieval_{window}.md").write_text(render_markdown(report))
    return report


def render_markdown(r: dict) -> str:
    f = lambda x: "n/a" if x is None else f"{x:.4f}"  # noqa: E731
    L = [f"# Retrieval evaluation: {r['dataset']}, window {r['window']} (validation)", "",
         f"> **{r['label']}**", "",
         f"- Code `{r['code_revision']}` · config `{r['config_digest']}` · seed "
         f"{r['seeds']['numpy']} · locked test opened: **{r['locked_test_opened']}**",
         f"- {r['protocol']['decisions']} positive-bearing decisions, the same for every "
         f"system · catalog {r['data']['catalog_size']} · budget "
         f"{r['protocol']['candidate_budget']} · k = {r['protocol']['k']}",
         f"- Retrieval: {r['protocol']['retrieval']}",
         f"- Hardware: {r['hardware'].get('cpu')}, {r['hardware']['cpu_count']} cores, "
         f"Python {r['hardware']['python']}", ""]
    if r["training"]:
        L += ["## Two-tower training (window A only)", "",
              "| Variant | Epochs (chosen on A holdout) | Holdout R@100 | Params | Train s | "
              "Peak RSS MB | Index bytes | Bundle |", "|---|---:|---:|---:|---:|---:|---:|---|"]
        for n, t in r["training"].items():
            L.append(f"| {n} | {t['chosen_epochs']} | {t['best_holdout_recall@100']:.4f} | "
                     f"{t['parameters']} | {t['runtime_seconds']} | {t['peak_rss_mb']} | "
                     f"{t['index_bytes']} | `{t['bundle_id']}` |")
        L.append("")
    L += ["## Leaderboard", "",
          "| System | Recall@100 | nDCG@10 | HitRate@10 | Coverage@10 | Diversity@10 | "
          "Long-tail@10 | Candidate miss | ms/decision |",
          "|---|---:|---:|---:|---:|---:|---:|---:|---:|"]
    for m, s in r["leaderboard"].items():
        L.append(f"| {m} | {f(s['recall@100'])} | {f(s['ndcg@10'])} | {f(s['hit@10'])} | "
                 f"{f(s['coverage@10'])} | {f(s['diversity@10'])} | "
                 f"{f(s['long_tail_share@10'])} | {f(s['candidate_miss_rate'])} | "
                 f"{s['mean_ms_per_decision']:.3f} |")
    L += ["", "## Paired bootstrap, nDCG@10 (viewers resampled, 95% CI)", "",
          "| Baseline → Other | Baseline | Other | Abs. diff | 95% CI | Relative |",
          "|---|---:|---:|---:|---|---:|"]
    for b in r["paired_bootstrap"]:
        rel = "n/a" if b["relative_lift"] is None else f"{100 * b['relative_lift']:+.1f}%"
        L.append(f"| {b['baseline']} → {b['other']} | {b['baseline_mean']:.4f} | "
                 f"{b['other_mean']:.4f} | {b['abs_diff']:+.4f} | "
                 f"[{b['ci95'][0]:+.4f}, {b['ci95'][1]:+.4f}] | {rel} |")
    L += ["", "## Paired bootstrap, Recall@100 (candidate generation, 95% CI)", "",
          "| Baseline → Other | Baseline | Other | Abs. diff | 95% CI |",
          "|---|---:|---:|---:|---|"]
    for b in r["paired_bootstrap_recall@100"]:
        L.append(f"| {b['baseline']} → {b['other']} | {b['baseline_mean']:.4f} | "
                 f"{b['other_mean']:.4f} | {b['abs_diff']:+.4f} | "
                 f"[{b['ci95'][0]:+.4f}, {b['ci95'][1]:+.4f}] |")
    L += ["", "## By viewers' prior likes (paired nDCG@10 difference)", "",
          "| Slice | Baseline → Other | n | Abs. diff | 95% CI |", "|---|---|---:|---:|---|"]
    for b in r["slice_bootstrap"]:
        L.append(f"| {b['slice']} | {b['baseline']} → {b['other']} | {b['n']} | "
                 f"{b['abs_diff']:+.4f} | [{b['ci95'][0]:+.4f}, {b['ci95'][1]:+.4f}] |")
    if r["fusion"]:
        L += ["", "## Fused retrieval (RRF of tower, item-CF, genre, popularity)", "",
              f"- Mean candidate union before truncation: {r['fusion']['mean_union_size']}",
              f"- Mean final candidates carrying each source: "
              f"{r['fusion']['mean_final_candidates_from_source']}"]
    h = r["hard_misses"]
    L += ["", "## Hard misses: two-tower (aggregate only)", ""]
    for key in ("candidate_miss (no target in top 100)", "candidate_hit"):
        L.append(f"- {key}: {h[key]}")
    for key, v in h.items():
        if key.startswith("hit@10 crosstab"):
            L.append(f"- {key}: {v}")
    L.append(f"- {h['note']}")
    s = r["selection"]
    L += ["", "## Selection (window C only)", "", f"- Rule: {s['rule']}",
          f"- Best on C: **{s['best_on_C']}** · Recommended: **{s['recommended']}**",
          f"- Reason: {s['reason']}", ""]
    return "\n".join(L)
