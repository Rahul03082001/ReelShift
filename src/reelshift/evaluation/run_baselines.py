"""Evaluate every baseline on one validation window and write the report."""

from __future__ import annotations

import json
import os
import platform
import subprocess
import time
from collections import defaultdict
from pathlib import Path

import numpy as np
import scipy

from reelshift.baselines.registry import fit_baselines, fit_catalog
from reelshift.config import (
    REPORTS_DIR,
    Config,
    code_revision,
    runs_dir,
    seed_everything,
    write_json,
)
from reelshift.data.catalog import user_context
from reelshift.data.prepare import Prepared
from reelshift.evaluation.bootstrap import paired_bootstrap
from reelshift.evaluation.examples import BUCKETS, build_decisions, history_bucket
from reelshift.evaluation.metrics import (
    coverage,
    head_items,
    hit_at_k,
    long_tail_share,
    ndcg_at_k,
    recall_at_k,
    slate_diversity,
)

COMPARISONS = [("popularity", "content"), ("popularity", "itemcf"),
               ("popularity", "hybrid"), ("itemcf", "hybrid")]


def hand_check() -> dict:
    """The worked example from the build prompt; raises if any metric drifts."""
    targets, ranked = {"A", "B"}, ["C", "A", "D", "B"]
    expected = (1 / np.log2(3)) / (1 + 1 / np.log2(3))
    got = {"recall@3": recall_at_k(ranked, targets, 3), "hit@3": hit_at_k(ranked, targets, 3),
           "ndcg@3": ndcg_at_k(ranked, targets, 3)}
    assert got["recall@3"] == 0.5 and got["hit@3"] == 1.0
    assert abs(got["ndcg@3"] - expected) < 1e-12 and abs(expected - 0.38685) < 1e-5
    assert ndcg_at_k(["C", "D"], targets, 3) == 0.0 and recall_at_k(["C", "D"], targets, 3) == 0
    return {k: round(v, 6) for k, v in got.items()} | {"passed": True}


def hardware() -> dict:
    info = {"machine": platform.machine(), "platform": platform.platform(),
            "cpu_count": os.cpu_count(), "python": platform.python_version(),
            "numpy": np.__version__, "scipy": scipy.__version__}
    try:
        info["cpu"] = subprocess.run(["sysctl", "-n", "machdep.cpu.brand_string"],
                                     capture_output=True, text=True, timeout=2).stdout.strip()
    except (OSError, subprocess.SubprocessError):
        info["cpu"] = platform.processor()
    return info


def _evaluate(models, decisions, catalog, cfg, collect_records):
    """Score every method on the same decisions with the same contract checks."""
    head = head_items(catalog.tiebreak, cfg.long_tail_head_fraction)
    per = {m: defaultdict(list) for m in models}
    slates = {m: [] for m in models}
    records, dmeta = [], []
    timing = {m: 0.0 for m in models}
    for d in decisions:
        ctx = user_context(catalog, d.history, cfg.max_history_positives)
        liked, seen = ctx.liked, ctx.seen
        n_elig = catalog.n_items - seen.size
        tgt = np.fromiter(d.targets, dtype=np.int64)
        n_pos = sum(1 for x in d.history.positives if catalog.idx(x) is not None)
        rec_row = {"cohort": d.cohort, "n_targets": len(d.targets),
                   "history_bucket": history_bucket(n_pos)}
        dmeta.append({"bucket": history_bucket(n_pos), "n_targets": int(tgt.size),
                      "target_pop_percentile": float(np.mean(catalog.tiebreak[tgt])
                                                     / catalog.n_items) if tgt.size else None,
                      "target_head_share": float(np.mean(head[tgt])) if tgt.size else None})
        for m in models:
            t0 = time.perf_counter()
            rl = models[m].recommend(liked, seen, cfg.budget, ctx)
            timing[m] += time.perf_counter() - t0
            ranked = rl.idx.tolist()
            # Contract checks on every decision.
            if len(set(ranked)) != len(ranked):
                raise AssertionError(f"{m}: duplicate candidates")
            if set(ranked) & set(seen.tolist()):
                raise AssertionError(f"{m}: seen item in slate")
            if len(ranked) != min(cfg.budget, n_elig):
                raise AssertionError(f"{m}: candidate budget violated ({len(ranked)})")
            r100 = recall_at_k(ranked, d.targets, cfg.budget)
            nd = ndcg_at_k(ranked, d.targets, cfg.k)
            hit = hit_at_k(ranked, d.targets, cfg.k)
            per[m]["recall@100"].append(r100)
            per[m]["ndcg@10"].append(nd)
            per[m]["hit@10"].append(hit)
            per[m]["candidate_miss"].append(1.0 if r100 == 0 else 0.0)
            per[m]["ranking_miss"].append(1.0 if (r100 > 0 and hit == 0) else 0.0)
            per[m]["fallback"].append(1.0 if rl.fallback else 0.0)
            per[m]["bucket"].append(history_bucket(n_pos))
            slates[m].append(ranked[:cfg.k])
            if "union_size" in rl.stats and not rl.fallback:
                per[m]["union_size"].append(rl.stats["union_size"])
                for src, n in rl.stats.get("final_from_source", {}).items():
                    per[m]["from:" + src].append(n)
            rec_row[m] = {"ndcg@10": round(nd, 6), "recall@100": round(r100, 6)}
        if collect_records:
            records.append(rec_row)
    return per, slates, records, timing, head, dmeta


def _summary(per, slates, catalog, head, timing, n):
    out = {}
    for m in per:
        divs = [slate_diversity(s, catalog.genres) for s in slates[m]]
        valid = [x for x in divs if x is not None]
        out[m] = {
            "decisions": n,
            "recall@100": round(float(np.mean(per[m]["recall@100"])), 6),
            "ndcg@10": round(float(np.mean(per[m]["ndcg@10"])), 6),
            "hit@10": round(float(np.mean(per[m]["hit@10"])), 6),
            "coverage@10": round(coverage(slates[m], catalog.n_items), 6),
            "diversity@10": round(float(np.mean(valid)), 6) if valid else None,
            "diversity_undefined_slates": len(divs) - len(valid),
            "long_tail_share@10": round(long_tail_share(slates[m], head), 6),
            "candidate_miss_rate": round(float(np.mean(per[m]["candidate_miss"])), 6),
            "ranking_miss_rate": round(float(np.mean(per[m]["ranking_miss"])), 6),
            "fallback_rate": round(float(np.mean(per[m]["fallback"])), 6),
            "mean_ms_per_decision": round(1000 * timing[m] / n, 3),
        }
    return out


def _slices(per):
    out = {}
    for m in per:
        by = defaultdict(list)
        for b, v in zip(per[m]["bucket"], per[m]["ndcg@10"], strict=True):
            by[b].append(v)
        out[m] = {b: {"decisions": len(v), "ndcg@10": round(float(np.mean(v)), 6)}
                  for b, v in sorted(by.items(), key=lambda x: BUCKETS.index(x[0]))}
    return out


def _slice_bootstrap(per, cfg, pairs=(("popularity", "itemcf"),
                                      ("popularity", "hybrid"))) -> list[dict]:
    """Paired nDCG@10 differences inside each history slice (diagnostic, same decisions)."""
    buckets = np.asarray(per["popularity"]["bucket"])
    out = []
    for b in BUCKETS:
        mask = buckets == b
        if mask.sum() < 2:
            continue
        for a, o in pairs:
            out.append({"slice": b, "baseline": a, "other": o, "metric": "ndcg@10",
                        **paired_bootstrap(np.asarray(per[a]["ndcg@10"])[mask],
                                           np.asarray(per[o]["ndcg@10"])[mask],
                                           cfg.bootstrap_resamples, cfg.seed)})
    return out


def run(p: Prepared, cfg: Config, window: str = "C", reports_dir: Path | None = None,
        local_dir: Path | None = None) -> dict:
    if window != "C":
        raise ValueError("Milestone 1 reports validation window C only; D stays locked")
    seeds = seed_everything(cfg.seed)
    started = time.perf_counter()
    catalog = fit_catalog(p, cfg)
    models, fit_info = fit_baselines(p, catalog, cfg)
    ds = build_decisions(p, catalog, cfg, window)
    ev = ds.evaluable
    if not ev:
        raise RuntimeError(f"no evaluable decisions in window {window}")
    per, slates, records, timing, head, _ = _evaluate(models, ev, catalog, cfg, True)
    leaderboard = _summary(per, slates, catalog, head, timing, len(ev))
    bootstrap = [{"baseline": a, "other": b, "metric": "ndcg@10",
                  **paired_bootstrap(per[a]["ndcg@10"], per[b]["ndcg@10"],
                                     cfg.bootstrap_resamples, cfg.seed)}
                 for a, b in COMPARISONS]
    cold = None
    if ds.cold_evaluable:
        cper, cslates, _, ctiming, _, _ = _evaluate(models, ds.cold_evaluable, catalog, cfg,
                                                    False)
        csum = _summary(cper, cslates, catalog, head, ctiming, len(ds.cold_evaluable))
        identical = all(cslates[m] == cslates["popularity"] for m in models)
        cold = {"popularity": csum["popularity"],
                "all_methods_identical_to_popularity": identical,
                "note": "No history: every method serves the popularity fallback by design."}
    report = {
        "label": ("FIXTURE (synthetic, original fictional data) - pipeline check only, "
                  "NOT a research result" if p.is_fixture
                  else "MovieLens 1M - validation window C (offline, predictive)"),
        "dataset": p.dataset_id,
        "window": window,
        "locked_test_opened": False,
        "code_revision": code_revision(),
        "config_digest": cfg.digest(),
        "seeds": seeds,
        "hardware": hardware(),
        "metric_hand_check": hand_check(),
        "data": {
            "source_sha256": p.manifest["source_sha256"],
            "input_events_sha256": p.manifest["input_events_sha256"],
            "cutoffs_utc": p.manifest["cutoffs_utc"],
            "actual_fractions": p.manifest["actual_fractions"],
            "windows": {k: {"events": v["events"], "users": v["users"], "items": v["items"]}
                        for k, v in p.manifest["windows"].items()},
            "catalog_size": catalog.n_items,
            "genres": len(catalog.genre_vocab),
        },
        "protocol": {
            "candidate_budget": cfg.budget, "k": cfg.k,
            "positive_threshold": cfg.positive_threshold,
            "horizon_groups": cfg.horizon_groups,
            "min_prior_items": cfg.min_prior_items,
            "max_history_positives": cfg.max_history_positives,
            "tie_break": "score desc, then A-window popularity desc, then item ID asc",
        },
        "fit": fit_info,
        "decisions": ds.log,
        "leaderboard": leaderboard,
        "slices_by_prior_positives": _slices(per),
        "slice_bootstrap": _slice_bootstrap(per, cfg),
        "paired_bootstrap": bootstrap,
        "cold_start": cold,
        "seconds_total": round(time.perf_counter() - started, 3),
    }
    out_dir = (reports_dir or REPORTS_DIR) / p.dataset_id
    write_json(out_dir / f"baselines_{window}.json", report)
    (out_dir / f"baselines_{window}.md").write_text(render_markdown(report))
    local = (local_dir or runs_dir(p.dataset_id)) / f"baselines_{window}"
    local.mkdir(parents=True, exist_ok=True)
    with open(local / "per_decision.jsonl", "w") as f:  # local only; contains no user IDs
        for row in records:
            f.write(json.dumps(row) + "\n")
    return report


def _fmt(x) -> str:
    if x is None:
        return "n/a"
    return f"{x:.4f}" if isinstance(x, float) else str(x)


def render_markdown(r: dict) -> str:
    lines = [f"# Baseline leaderboard: {r['dataset']}, window {r['window']} (validation)", "",
             f"> **{r['label']}**", "",
             f"- Code revision: `{r['code_revision']}` · config `{r['config_digest']}` · "
             f"seed {r['seeds']['numpy']}",
             f"- Input events SHA-256: `{r['data']['input_events_sha256'][:16]}…`",
             "- Cutoffs (UTC): " + ", ".join(f"{k} = {v}" for k, v in
                                               r["data"]["cutoffs_utc"].items()),
             f"- Catalog (items with ≥1 A rating): {r['data']['catalog_size']} · "
             f"genres: {r['data']['genres']}",
             f"- Hardware: {r['hardware'].get('cpu') or r['hardware']['machine']}, "
             f"{r['hardware']['cpu_count']} cores, Python {r['hardware']['python']}",
             f"- Locked test window D opened: **{r['locked_test_opened']}**", "",
             "## Windows", "", "| Window | Events | Users | Items |", "|---|---:|---:|---:|"]
    for k, v in r["data"]["windows"].items():
        lines.append(f"| {k} | {v['events']} | {v['users']} | {v['items']} |")
    d = r["decisions"]
    lines += ["", "## Decisions (one per viewer)", ""]
    for key in ("window_users", "primary_decisions", "evaluable_decisions",
                "primary_zero_eligible_targets", "window_users_without_primary_decision",
                "cold_decisions", "cold_evaluable_decisions", "fraction_evaluable",
                "fraction_no_history", "targets_total", "targets_per_evaluable_decision_mean",
                "excluded_positives_seen", "excluded_positives_outside_catalog"):
        lines.append(f"- {key.replace('_', ' ')}: {d[key]}")
    lines.append(f"- horizon groups available: {d['horizon_groups_available']}")
    lines.append(f"- evaluable decisions by prior positives: {d['evaluable_by_prior_positives']}")
    lines += ["", f"## Leaderboard (n = {d['evaluable_decisions']} positive-bearing decisions, "
              f"budget {r['protocol']['candidate_budget']}, k = {r['protocol']['k']})", "",
              "| Method | Recall@100 | nDCG@10 | HitRate@10 | Coverage@10 | Diversity@10 | "
              "Long-tail@10 | Candidate miss | Ranking miss | ms/decision |",
              "|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|"]
    for m, s in r["leaderboard"].items():
        lines.append(f"| {m} | {_fmt(s['recall@100'])} | {_fmt(s['ndcg@10'])} | "
                     f"{_fmt(s['hit@10'])} | {_fmt(s['coverage@10'])} | "
                     f"{_fmt(s['diversity@10'])} | {_fmt(s['long_tail_share@10'])} | "
                     f"{_fmt(s['candidate_miss_rate'])} | {_fmt(s['ranking_miss_rate'])} | "
                     f"{_fmt(s['mean_ms_per_decision'])} |")
    lines += ["", "## Paired bootstrap, nDCG@10 (resampling viewers, 95% interval)", "",
              "| Baseline → Other | Baseline | Other | Abs. diff | 95% CI | Relative |",
              "|---|---:|---:|---:|---|---:|"]
    for b in r["paired_bootstrap"]:
        rel = "n/a" if b["relative_lift"] is None else f"{100 * b['relative_lift']:+.1f}%"
        lines.append(f"| {b['baseline']} → {b['other']} | {b['baseline_mean']:.4f} | "
                     f"{b['other_mean']:.4f} | {b['abs_diff']:+.4f} | "
                     f"[{b['ci95'][0]:+.4f}, {b['ci95'][1]:+.4f}] | {rel} |")
    present = {b for s in r["slices_by_prior_positives"].values() for b in s}
    buckets = [b for b in BUCKETS if b in present]
    lines += ["", "## nDCG@10 by prior positives in catalog", "",
              "| Method | " + " | ".join(buckets) + " |"]
    lines.append("|---|" + "---:|" * len(buckets))
    for m, s in r["slices_by_prior_positives"].items():
        cells = [f"{s[b]['ndcg@10']:.4f} (n={s[b]['decisions']})" if b in s else "n/a"
                 for b in buckets]
        lines.append(f"| {m} | " + " | ".join(cells) + " |")
    lines += ["", "## Paired nDCG@10 differences by slice (diagnostic)", "",
              "| Slice | Baseline → Other | n | Abs. diff | 95% CI |", "|---|---|---:|---:|---|"]
    for b in r["slice_bootstrap"]:
        lines.append(f"| {b['slice']} | {b['baseline']} → {b['other']} | {b['n']} | "
                     f"{b['abs_diff']:+.4f} | [{b['ci95'][0]:+.4f}, {b['ci95'][1]:+.4f}] |")
    lines += ["", "## Cold start (no prior history)", ""]
    if r["cold_start"]:
        c = r["cold_start"]["popularity"]
        lines.append(f"- {c['decisions']} decisions · popularity nDCG@10 {c['ndcg@10']:.4f} · "
                     f"HitRate@10 {c['hit@10']:.4f} · Recall@100 {c['recall@100']:.4f}")
        lines.append(f"- All methods identical to popularity: "
                     f"{r['cold_start']['all_methods_identical_to_popularity']}")
    else:
        lines.append("- No evaluable cold decisions in this window.")
    f = r["fit"]
    lines += ["", "## Fit (window A only)", "",
              f"- A events: {f['fit_events']} · like matrix {f['like_matrix']}",
              f"- item-CF: {f['itemcf']}", f"- fit seconds: {f['fit_seconds']} · total seconds: "
              f"{r['seconds_total']}", "",
              f"Metric hand check (prompt example): {r['metric_hand_check']}", ""]
    return "\n".join(lines)
