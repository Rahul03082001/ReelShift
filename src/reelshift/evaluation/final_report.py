"""`make report`: one evaluation summary built only from the aggregate reports.

Reads `reports/<data>/{baselines_C, retrieval_C, validation_C, benchmark, frozen_manifest,
final_test_D}.json`; never reads row-level data. Until the locked test has been opened the
summary is explicitly validation-only. MovieLens writes the headline files
`reports/metrics.json` and `reports/evaluation.md`; the fixture writes under
`reports/fixture/` and is stamped as synthetic.
"""

from __future__ import annotations

import json
from datetime import UTC, datetime
from pathlib import Path

from reelshift.config import REPORTS_DIR, write_json

EXPERIMENT = {
    "status": "designed, not run; nothing here is an A/B test result",
    "primary_metric": "save events per eligible feed session",
    "denominator": "feed sessions that rendered at least one personalized or fallback slate",
    "attribution_window": "saves within the same session, up to 30 minutes after the slate",
    "randomization_unit": "viewer (account), sticky for the whole experiment",
    "arms": "control = popularity feed; treatment = frozen champion pipeline",
    "guardrails": ["hides per session", "error rate", "fallback rate", "p95 feed latency",
                   "empty or short slates"],
    "missing_data": "sessions with failed feed requests stay in the denominator with zero "
                    "saves (intention to treat); logging gaps are reported, not imputed",
    "stopping_rule": "fixed horizon from a power calculation on pre-period save rates; no "
                     "peeking-based early stop; guardrail breach stops the treatment",
}


def _load(d: Path, name: str) -> dict | None:
    f = d / f"{name}.json"
    return json.loads(f.read_text()) if f.is_file() else None


def output_paths(dataset: str, reports_dir: Path | None = None) -> tuple[Path, Path]:
    base = reports_dir or REPORTS_DIR
    out = base if dataset == "ml-1m" else base / dataset
    return out / "metrics.json", out / "evaluation.md"


def build(dataset: str, reports_dir: Path | None = None) -> dict:
    rd = (reports_dir or REPORTS_DIR) / dataset
    base = _load(rd, "baselines_C")
    retr = _load(rd, "retrieval_C")
    val = _load(rd, "validation_C")
    if not (base and retr and val):
        raise FileNotFoundError(f"need baselines_C, retrieval_C and validation_C in {rd}: "
                                "run make baselines, make retrieve-eval and make validate")
    bench = _load(rd, "benchmark")
    frozen = _load(rd, "frozen_manifest")
    final = _load(rd, "final_test_D")
    n = {r["protocol"]["decisions"] if "decisions" in r["protocol"] else
         r["decisions"]["evaluable_decisions"] for r in (base, retr, val)}
    if len(n) != 1:
        raise ValueError(f"window-C reports disagree on the decision count: {sorted(n)}")
    if final and frozen and final["frozen"]["manifest_sha256"] != frozen["manifest_sha256"]:
        raise ValueError("final_test_D.json was produced under a different frozen manifest")

    systems = {}
    for src, rep in (("baselines_C", base), ("retrieval_C", retr), ("validation_C", val)):
        for name, s in rep["leaderboard"].items():
            if name not in systems:
                systems[name] = {**{k: s[k] for k in ("recall@100", "ndcg@10", "hit@10",
                                                      "coverage@10", "diversity@10",
                                                      "long_tail_share@10")},
                                 "source": src}
    opened = bool(final)
    status = ("final: locked test opened" + (" (FORCED RERUN)" if final and final["forced_rerun"]
                                             else "")
              if opened else "validation-only: the locked test window D has not been opened")
    metrics = {
        "label": ("FIXTURE (synthetic) - pipeline check only, NOT a research result"
                  if dataset == "fixture" else "MovieLens 1M (offline, predictive)"),
        "dataset": dataset,
        "status": status,
        "locked_test_opened": opened,
        "generated_utc": datetime.now(UTC).replace(microsecond=0).isoformat(),
        "data": {"input_events_sha256": val["data"]["input_events_sha256"],
                 "cutoffs_utc": val["data"]["cutoffs_utc"],
                 "catalog_size": val["data"]["catalog_size"],
                 "windows": frozen["data"]["windows"] if frozen else None},
        "protocol": {"candidate_budget": val["protocol"]["candidate_budget"],
                     "k": val["protocol"]["k"], "primary_metric": "ndcg@10",
                     "uncertainty": "paired bootstrap over viewers, 95% CI",
                     "seeds": val["seeds"]},
        "validation_C": {
            "decisions": next(iter(n)),
            "counts": base["decisions"],
            "cold_start": base.get("cold_start"),
            "systems": systems,
            "paired": base["paired_bootstrap"] + retr["paired_bootstrap"]
                      + val["paired_bootstrap"],
            "taste_shift": val["taste_shift"],
            "selection": val["selection"],
        },
        "frozen": ({k: frozen[k] for k in ("frozen_utc", "champion", "code_revision",
                                           "config_digest", "manifest_sha256",
                                           "planned_comparisons", "bundles",
                                           "served_release", "served_matches_champion")}
                   if frozen else None),
        "locked_test_D": ({k: final[k] for k in ("attempt", "forced_rerun", "champion",
                                                 "counts", "primary", "leaderboard",
                                                 "paired_bootstrap", "slice_bootstrap",
                                                 "taste_shift", "miss_breakdown",
                                                 "win_loss_vs_popularity")}
                          if final else None),
        "latency": ({k: bench[k] for k in ("model_version", "machine", "http_included",
                                           "warmup_requests", "sessions", "session_mix",
                                           "request_mix", "server_startup_s", "runs",
                                           "target", "target_met_at_concurrency_4",
                                           "warnings")}
                    if bench else None),
        "hardware": val["hardware"],
        "failure_analysis": {"ranker_miss_breakdown": val["ranker_miss_breakdown"],
                             "win_loss_vs_popularity_C": val["win_loss_vs_popularity"],
                             "tower_hard_misses_C": retr.get("hard_misses")},
        "provenance": {r: {"code_revision": x["code_revision"],
                           "config_digest": x["config_digest"]}
                       for r, x in (("baselines_C", base), ("retrieval_C", retr),
                                    ("validation_C", val))
                       } | ({"final_test_D": {"code_revision": final["frozen"]["code_revision"],
                                              "config_digest": final["frozen"]["config_digest"]}}
                            if final else {}),
        "online_experiment_design": EXPERIMENT,
    }
    mpath, epath = output_paths(dataset, reports_dir)
    write_json(mpath, metrics)
    epath.write_text(render_markdown(metrics))
    return metrics


def _f(x) -> str:
    return "n/a" if x is None else f"{x:.4f}"


def _ci(b: dict) -> str:
    return f"{b['abs_diff']:+.4f} [{b['ci95'][0]:+.4f}, {b['ci95'][1]:+.4f}]"


def render_markdown(m: dict) -> str:
    v, d = m["validation_C"], m["data"]
    L = [f"# ReelShift evaluation: {m['dataset']}", "",
         f"> **{m['label']}** · **Status: {m['status']}**", "",
         "Offline and predictive: a target is a title the viewer later rated 4 or 5. These "
         "are not clicks, views or purchases, and no number here is an A/B test.", "",
         "## Data and protocol", "",
         f"- Input events SHA-256 `{d['input_events_sha256'][:16]}…`; catalog "
         f"{d['catalog_size']} titles (rated at least once in A).",
         "- Cutoffs (UTC): " + ", ".join(f"{k} {v}" for k, v in d["cutoffs_utc"].items())
         + ". A < T0 ≤ B < T1 ≤ C < T2 ≤ D."]
    if d["windows"]:
        L.append("- Windows: " + "; ".join(f"{w} {x['events']:,} events, {x['users']:,} "
                                             f"viewers" for w, x in d["windows"].items()))
    p = m["protocol"]
    L += [f"- Candidate budget {p['candidate_budget']}, k = {p['k']}, primary metric "
          f"nDCG@10, {p['uncertainty']}; seeds {p['seeds']}.",
          f"- Hardware: {m['hardware'].get('cpu')}, {m['hardware']['cpu_count']} cores, "
          f"Python {m['hardware']['python']}.", "",
          f"## Validation, window C ({v['decisions']} decisions, same for every system)", ""]
    c = v["counts"]
    L += [f"- {c['window_users']} viewers in C; {c['evaluable_decisions']} evaluable "
          f"decisions ({100 * c['fraction_evaluable']:.1f}% of primary decisions); "
          f"{c['cold_decisions']} cold (no history), evaluated separately.",
          f"- By prior likes: {c['evaluable_by_prior_positives']}.", "",
          "| System | Recall@100 | nDCG@10 | HitRate@10 | Coverage@10 | Diversity@10 | "
          "Long-tail@10 | Report |", "|---|---:|---:|---:|---:|---:|---:|---|"]
    champ = v["selection"]["recommended"]
    for name, s in v["systems"].items():
        tag = " **(chosen)**" if name == champ else ""
        L.append(f"| {name}{tag} | {_f(s['recall@100'])} | {_f(s['ndcg@10'])} | "
                 f"{_f(s['hit@10'])} | {_f(s['coverage@10'])} | {_f(s['diversity@10'])} | "
                 f"{_f(s['long_tail_share@10'])} | {s['source']} |")
    sel = v["selection"]
    L += ["", f"**Selection (C only):** {sel['rule']}. Best on C: {sel['best_on_C']}; chosen: "
          f"**{champ}**. {sel['reason']}."]
    if "recommended_vs_popularity" in sel:
        L.append(f"Chosen vs popularity on C: nDCG@10 {_ci(sel['recommended_vs_popularity'])}.")
    L += ["", "Key paired differences on C (nDCG@10, 95% CI):", ""]
    keep = {("popularity", "itemcf"), ("popularity", "tower"), ("itemcf", "ranker"),
            ("popularity", "ranker"), ("popularity", "ranker_no_cf"),
            ("tower_long_only", "tower"), ("ranker_no_recent", "ranker"),
            ("ranker_no_cf", "ranker")}
    done = set()
    for b in v["paired"]:
        key = (b["baseline"], b["other"])
        if key in keep and key not in done:
            done.add(key)
            L.append(f"- {b['baseline']} → {b['other']}: {_ci(b)}")
    t = v["taste_shift"]
    L += ["", f"Taste-shift slice (threshold {t['threshold_from_B']} from B): "
          + "; ".join(f"{k} n={e['decisions']}" for k, e in t["slices"].items()) + "."]

    L += ["", "## Locked test, window D", ""]
    fz, fd = m["frozen"], m["locked_test_D"]
    if fz:
        L.append(f"- Frozen {fz['frozen_utc']}: champion **{fz['champion']}**, code "
                 f"`{fz['code_revision']}`, manifest `{fz['manifest_sha256'][:16]}`. Planned "
                 f"comparisons: " + ", ".join(f"{a} → {b}" for a, b in
                                             fz["planned_comparisons"]) + ".")
    else:
        L.append("- Not frozen yet (`make freeze`).")
    if fd:
        pr = fd["primary"]
        a = fd["attempt"]
        L += [f"- Opened {a['opened_utc']} (attempt {a['attempt']}"
              + (f", FORCED RERUN: {a['forced_rerun_reason']}" if fd["forced_rerun"] else "")
              + f"); {fd['counts']['evaluable_decisions']} evaluable decisions.",
              f"- **Primary: {pr['other']} vs {pr['baseline']}, nDCG@10 {pr['other_mean']:.4f}"
              f" vs {pr['baseline_mean']:.4f}, difference {_ci(pr)}.**", "",
              "| System | Recall@100 | nDCG@10 | HitRate@10 | Coverage@10 |",
              "|---|---:|---:|---:|---:|"]
        for name, s in fd["leaderboard"].items():
            tag = " **(champion)**" if name == fd["champion"] else ""
            L.append(f"| {name}{tag} | {_f(s['recall@100'])} | {_f(s['ndcg@10'])} | "
                     f"{_f(s['hit@10'])} | {_f(s['coverage@10'])} |")
        L += ["", "Planned comparisons on D:", ""]
        L += [f"- {b['baseline']} → {b['other']}: {_ci(b)}" for b in fd["paired_bootstrap"]]
    else:
        L.append("- **Not opened.** This report is validation-only. The locked test runs once, "
                 "only on explicit request: `make final-test DATA=ml-1m CONFIRM=1`.")

    L += ["", "## Latency (local)", ""]
    lat = m["latency"]
    if lat:
        mc = lat["machine"]
        L += [f"{mc.get('cpu')}, {mc['cpu_count']} cores, {mc['uvicorn_workers']} uvicorn "
              f"worker, torch threads {mc['torch_threads']}; HTTP included: "
              f"{lat['http_included']}; {lat['warmup_requests']} warm-up requests; "
              f"{lat['session_mix']}; {lat['request_mix']}; model "
              f"{lat['model_version'].get('pipeline')} ({lat['model_version'].get('release_id')}).",
              "", "| Concurrency | Requests | p50 ms | p95 ms | p99 ms | req/s | Failures | "
              "Warm personalized p95 ms |", "|---:|---:|---:|---:|---:|---:|---:|---:|"]
        for r in lat["runs"]:
            L.append(f"| {r['concurrency']} | {r['requests']} | {r['p50_ms']} | {r['p95_ms']} "
                     f"| {r['p99_ms']} | {r['throughput_rps']} | {r['failures']} | "
                     f"{r['warm_personalized']['p95_ms']} |")
        L += ["", f"Target: {lat['target']}. Met: {lat['target_met_at_concurrency_4']}.",
              "", "Caveats: " + "; ".join(lat["warnings"]) + "."]
    else:
        L.append("No benchmark yet (`make benchmark`).")

    fa = m["failure_analysis"]
    L += ["", "## Failure analysis (aggregate only)", "",
          f"- Ranker on C: candidate miss rate {fa['ranker_miss_breakdown']['candidate_miss_rate']}"
          f" (no target in the tower's 100: reordering cannot help), ranking miss rate "
          f"{fa['ranker_miss_breakdown']['ranking_miss_rate']} (a target was in the pool but "
          "not in the top 10).",
          "- Wins and losses vs popularity on C, as aggregate profiles: "
          + "; ".join(f"{k}: {x.get('decisions')} decisions"
                      for k, x in fa["win_loss_vs_popularity_C"].items() if isinstance(x, dict)),
          "", "## Online experiment (designed, not run)", ""]
    for k, x in m["online_experiment_design"].items():
        L.append(f"- {k.replace('_', ' ')}: {', '.join(x) if isinstance(x, list) else x}")
    L += ["", "## Provenance", ""]
    for r, x in m["provenance"].items():
        L.append(f"- {r}: code `{x['code_revision']}`, config `{x['config_digest']}`")
    L.append("")
    return "\n".join(L)
