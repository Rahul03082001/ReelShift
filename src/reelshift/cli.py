"""ReelShift command line. Every subcommand runs real code and exits non-zero on failure."""

from __future__ import annotations

import argparse
import json
import os
import sys
from pathlib import Path

from reelshift.config import DATASETS, load_config
from reelshift.data.movielens import DataError

IMPLEMENTED = {
    "prepare": "ingest + validate + profile + chronological split manifest",
    "baselines": "fit popularity / content / item-CF / hybrid on A, report on window C",
    "train": "train two-tower variants on window A (early stop on an A holdout), export bundles",
    "retrieve-eval": "evaluate towers + fused retrieval vs baselines on window C",
    "ranker": "fit XGBoost rankers on window B over the tower's 100 candidates",
    "validate": "ranker vs references, ablations, taste-shift slice on window C",
    "release": "snapshot the chosen tower + ranker into a verified release and promote it",
    "rollback": "point CURRENT back at the previous verified release",
    "verify-release": "check every file and component of the CURRENT release",
    "serve": "run the demo API (and web UI if built) on localhost",
    "demo": "scripted product demo against the API, verifying every state change",
    "benchmark": "HTTP load test: warm-up, then measured requests at concurrency 1 and 4",
    "freeze": "lock the C-selected pipeline, comparators and planned comparisons before D",
    "final-test": "evaluate the frozen pipeline on the locked window D, once (needs --confirm)",
    "report": "reports/metrics.json + evaluation.md from the aggregate reports",
    "trace": "deterministic M1 baseline trace for fictional profiles (fixture)",
    "fixture": "regenerate fixtures/demo deterministically (seed 42)",
    "handcheck": "print the worked metric example from the build prompt",
}


def _cmd_prepare(a) -> int:
    from reelshift.data.prepare import prepare, prepared_dir

    p = prepare(a.data, load_config(), Path(a.archive) if a.archive else None)
    m, prof = p.manifest, p.profile
    tag = "  (FIXTURE: synthetic, not MovieLens)" if p.is_fixture else ""
    print(f"[prepare] dataset={p.dataset_id}{tag}")
    print(f"  raw rating rows {prof['raw_rating_rows']}, retained {prof['retained_events']}, "
          f"duplicates removed {prof['exact_duplicates_removed']}, "
          f"rejected {prof['rejected_by_reason']}")
    print(f"  users {prof['unique_users']}, rated items {prof['unique_rated_items']}, "
          f"range {prof['date_range_utc'][0]} -> {prof['date_range_utc'][1]}")
    print(f"  cutoffs {m['cutoffs_utc']}")
    for w, v in m["windows"].items():
        print(f"  window {w}: {v['events']} events, {v['users']} users, {v['items']} items")
    print(f"  input events sha256 {m['input_events_sha256']}")
    print(f"  wrote {prepared_dir(p.dataset_id)}")
    return 0


def _cmd_baselines(a) -> int:
    from reelshift.config import REPORTS_DIR
    from reelshift.data.prepare import load_prepared
    from reelshift.evaluation.run_baselines import run

    r = run(load_prepared(a.data), load_config(), a.window)
    print(f"[baselines] {r['label']}")
    d = r["decisions"]
    print(f"  window {r['window']}: {d['window_users']} viewers, "
          f"{d['evaluable_decisions']} evaluable decisions, {d['cold_decisions']} cold")
    print(f"  {'method':<11} {'Recall@100':>10} {'nDCG@10':>8} {'Hit@10':>7} {'Cov@10':>7}")
    for m, s in r["leaderboard"].items():
        print(f"  {m:<11} {s['recall@100']:>10.4f} {s['ndcg@10']:>8.4f} {s['hit@10']:>7.4f} "
              f"{s['coverage@10']:>7.4f}")
    for b in r["paired_bootstrap"]:
        print(f"  nDCG@10 {b['other']} - {b['baseline']}: {b['abs_diff']:+.4f} "
              f"95% CI [{b['ci95'][0]:+.4f}, {b['ci95'][1]:+.4f}]")
    print(f"  report: {REPORTS_DIR / r['dataset'] / ('baselines_' + r['window'] + '.md')}")
    return 0


def _cmd_train(a) -> int:
    from reelshift.config import REPORTS_DIR
    from reelshift.data.prepare import load_prepared
    from reelshift.retrieval.train import models_dir, train_all

    p = load_prepared(a.data)
    tag = " (FIXTURE: synthetic, not MovieLens)" if p.is_fixture else ""
    print(f"[train] dataset={p.dataset_id}{tag}; CPU; fit window A only")
    train_all(p, load_config(), REPORTS_DIR, a.variant)
    print(f"  bundles: {models_dir(p.dataset_id)}")
    print(f"  curves:  {REPORTS_DIR / p.dataset_id / 'tower_training.json'}")
    return 0


def _cmd_retrieve_eval(a) -> int:
    from reelshift.config import REPORTS_DIR
    from reelshift.data.prepare import load_prepared
    from reelshift.evaluation.run_retrieval import run

    r = run(load_prepared(a.data), load_config())
    print(f"[retrieve-eval] {r['label']}")
    print(f"  {r['protocol']['decisions']} decisions in window {r['window']}")
    print(f"  {'system':<16} {'Recall@100':>10} {'nDCG@10':>8} {'Hit@10':>7} {'Cov@10':>7}")
    for m, x in r["leaderboard"].items():
        print(f"  {m:<16} {x['recall@100']:>10.4f} {x['ndcg@10']:>8.4f} {x['hit@10']:>7.4f} "
              f"{x['coverage@10']:>7.4f}")
    for b in r["paired_bootstrap"]:
        print(f"  nDCG@10 {b['other']} - {b['baseline']}: {b['abs_diff']:+.4f} "
              f"95% CI [{b['ci95'][0]:+.4f}, {b['ci95'][1]:+.4f}]")
    print(f"  selection: {r['selection']['recommended']} ({r['selection']['reason']})")
    print(f"  report: {REPORTS_DIR / r['dataset'] / 'retrieval_C.md'}")
    return 0


def _cmd_ranker(a) -> int:
    from reelshift.config import REPORTS_DIR
    from reelshift.data.prepare import load_prepared
    from reelshift.ranking.ranker import train_rankers
    from reelshift.retrieval.train import models_dir

    p = load_prepared(a.data)
    tag = " (FIXTURE: synthetic, not MovieLens)" if p.is_fixture else ""
    print(f"[ranker] dataset={p.dataset_id}{tag}; fit window B only")
    r = train_rankers(p, load_config(), REPORTS_DIR)
    t = r["taste_shift"]
    print(f"  taste-shift threshold (B, q={t['quantile']}): {t['threshold']} "
          f"({t['defined']}/{t['decisions']} B decisions defined)")
    print(f"  bundles: {models_dir(p.dataset_id)}")
    print(f"  report:  {REPORTS_DIR / p.dataset_id / 'ranker_training.json'}")
    return 0


def _cmd_validate(a) -> int:
    from reelshift.config import REPORTS_DIR
    from reelshift.data.prepare import load_prepared
    from reelshift.evaluation.run_validation import run

    r = run(load_prepared(a.data), load_config())
    print(f"[validate] {r['label']}")
    print(f"  {r['protocol']['decisions']} decisions in window {r['window']}")
    print(f"  {'system':<17} {'Recall@100':>10} {'nDCG@10':>8} {'Hit@10':>7} {'Cov@10':>7}")
    for m, x in r["leaderboard"].items():
        print(f"  {m:<17} {x['recall@100']:>10.4f} {x['ndcg@10']:>8.4f} {x['hit@10']:>7.4f} "
              f"{x['coverage@10']:>7.4f}")
    for b in r["paired_bootstrap"]:
        print(f"  nDCG@10 {b['other']} - {b['baseline']}: {b['abs_diff']:+.4f} "
              f"95% CI [{b['ci95'][0]:+.4f}, {b['ci95'][1]:+.4f}]")
    for sl, e in r["taste_shift"]["slices"].items():
        print(f"  taste slice {sl}: n={e['decisions']} " + " ".join(
            f"{m}={v:.4f}" for m, v in e["ndcg@10"].items()))
    print(f"  selection: {r['selection']['recommended']} ({r['selection']['reason']})")
    print(f"  report: {REPORTS_DIR / r['dataset'] / 'validation_C.md'}")
    return 0


def _release_ctx(data):
    from reelshift.baselines.registry import fit_catalog
    from reelshift.data.prepare import load_prepared
    from reelshift.serving.release import releases_dir

    cfg = load_config()
    p = load_prepared(data)
    return cfg, p, fit_catalog(p, cfg), releases_dir(p.dataset_id)


def _cmd_release(a) -> int:
    from reelshift.serving.release import create_release, promote

    cfg, p, catalog, root = _release_ctx(a.data)
    meta = create_release(p, cfg)
    ptr = promote(root, meta["release_id"], catalog, p)
    print(f"[release] {meta['release_id']} ({meta['pipeline']}; tower "
          f"{meta['tower_bundle_id']}, ranker {meta['ranker_bundle_id']}) verified")
    print(f"  CURRENT={ptr['current']} PREVIOUS={ptr['previous']}  ({root})")
    return 0


def _cmd_rollback(a) -> int:
    from reelshift.serving.release import rollback

    cfg, p, catalog, root = _release_ctx(a.data)
    ptr = rollback(root, catalog, p)
    print(f"[rollback] CURRENT={ptr['current']} PREVIOUS={ptr['previous']}")
    return 0


def _cmd_verify_release(a) -> int:
    from reelshift.serving.release import load_serving

    cfg, p, catalog, root = _release_ctx(a.data)
    rel, status = load_serving(root, catalog, p)
    print(json.dumps(status, indent=2))
    return 0 if status["status"] == "ready" else 2


def _cmd_serve(a) -> int:
    import logging

    import uvicorn

    from reelshift.serving.api import create_app

    logging.basicConfig(level=logging.WARNING)
    app = create_app(a.data, db_path=a.db)
    print(f"[serve] http://{a.host}:{a.port}  dataset={a.data}  (Ctrl-C to stop)", flush=True)
    uvicorn.run(app, host=a.host, port=a.port, log_level="warning", workers=1)
    return 0


def _cmd_demo(a) -> int:
    from reelshift.serving.scripted_demo import run

    return run(a.data)


def _cmd_benchmark(a) -> int:
    from reelshift.serving.benchmark import run

    return run(a.data, a.requests, a.warmup)


def _cmd_freeze(a) -> int:
    from reelshift.data.prepare import load_prepared
    from reelshift.evaluation.locked import freeze

    m = freeze(load_prepared(a.data), load_config(), force=a.force)
    print(f"[freeze] {m['label']}")
    print(f"  champion (chosen on C): {m['champion']}; comparators: {len(m['comparators'])}")
    print(f"  primary: nDCG@10 {m['primary']['other']} vs {m['primary']['baseline']}")
    print(f"  code {m['code_revision']} · config {m['config_digest']} · "
          f"{len(m['files'])} frozen files · manifest {m['manifest_sha256'][:16]}")
    print(f"  served release matches champion: {m['served_matches_champion']}")
    print(f"  wrote {m['path']}/manifest.json and reports/{a.data}/frozen_manifest.json")
    print("  window D was not read.")
    return 0


def _cmd_final_test(a) -> int:
    from reelshift.data.prepare import load_prepared
    from reelshift.evaluation.locked import final_test

    r = final_test(load_prepared(a.data), load_config(), a.confirm, a.force_rerun)
    pr = r["primary"]
    print(f"[final-test] {r['label']}")
    if r["forced_rerun"]:
        print(f"  FORCED RERUN (attempt {r['attempt']['attempt']}): "
              f"{r['attempt']['forced_rerun_reason']}")
    print(f"  {r['counts']['evaluable_decisions']} evaluable decisions in D; champion "
          f"{r['champion']}")
    print(f"  {'system':<17} {'Recall@100':>10} {'nDCG@10':>8} {'Hit@10':>7}")
    for m, s in r["leaderboard"].items():
        print(f"  {m:<17} {s['recall@100']:>10.4f} {s['ndcg@10']:>8.4f} {s['hit@10']:>7.4f}")
    print(f"  PRIMARY nDCG@10 {pr['other']} - {pr['baseline']}: {pr['abs_diff']:+.4f} "
          f"95% CI [{pr['ci95'][0]:+.4f}, {pr['ci95'][1]:+.4f}]")
    print(f"  report: reports/{a.data}/final_test_D.md")
    return 0


def _cmd_report(a) -> int:
    from reelshift.config import REPORTS_DIR
    from reelshift.evaluation.final_report import build, output_paths

    data = a.data or ("ml-1m" if (REPORTS_DIR / "ml-1m" / "validation_C.json").is_file()
                      else "fixture")
    m = build(data)
    mp, ep = output_paths(data)
    print(f"[report] {data}: {m['status']}")
    print(f"  wrote {mp} and {ep}")
    return 0


def _cmd_trace(a) -> int:
    from reelshift.serving.demo import run_demo

    print(run_demo(load_config(), a.profile))
    return 0


def _cmd_fixture(a) -> int:
    from reelshift.data.fixture import write

    print(json.dumps(write()))
    return 0


def _cmd_handcheck(a) -> int:
    from reelshift.evaluation.run_baselines import hand_check

    print("targets {A, B}, ranked [C, A, D, B], K = 3")
    print(json.dumps(hand_check()))
    return 0


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(prog="reelshift", description="ReelShift (Milestones 0-5). "
                                 "Implemented: " + "; ".join(f"{k}: {v}"
                                                             for k, v in IMPLEMENTED.items()))
    sub = ap.add_subparsers(dest="cmd", required=True)
    sp = sub.add_parser("prepare", help=IMPLEMENTED["prepare"])
    sp.add_argument("--data", choices=DATASETS, default="fixture")
    sp.add_argument("--archive", help="path to the official ml-1m.zip (ml-1m only)")
    sp.set_defaults(fn=_cmd_prepare)
    sb = sub.add_parser("baselines", help=IMPLEMENTED["baselines"])
    sb.add_argument("--data", choices=DATASETS, default="fixture")
    sb.add_argument("--window", default="C", choices=["C"],
                    help="validation only; the locked test window D is not reachable here")
    sb.set_defaults(fn=_cmd_baselines)
    st = sub.add_parser("train", help=IMPLEMENTED["train"])
    st.add_argument("--data", choices=DATASETS, default="fixture")
    st.add_argument("--variant", help="train only this variant (default: all configured)")
    st.set_defaults(fn=_cmd_train)
    sr = sub.add_parser("retrieve-eval", help=IMPLEMENTED["retrieve-eval"])
    sr.add_argument("--data", choices=DATASETS, default="fixture")
    sr.set_defaults(fn=_cmd_retrieve_eval)
    for name, fn in (("ranker", _cmd_ranker), ("validate", _cmd_validate)):
        sx = sub.add_parser(name, help=IMPLEMENTED[name])
        sx.add_argument("--data", choices=DATASETS, default="fixture")
        sx.set_defaults(fn=fn)
    for name, fn in (("release", _cmd_release), ("rollback", _cmd_rollback),
                     ("verify-release", _cmd_verify_release), ("demo", _cmd_demo)):
        sx = sub.add_parser(name, help=IMPLEMENTED[name])
        sx.add_argument("--data", choices=DATASETS, default="fixture")
        sx.set_defaults(fn=fn)
    sv = sub.add_parser("serve", help=IMPLEMENTED["serve"])
    sv.add_argument("--data", choices=DATASETS, default="fixture")
    sv.add_argument("--host", default="127.0.0.1")
    sv.add_argument("--port", type=int, default=int(os.environ.get("PORT", "8765")))
    sv.add_argument("--db", help="SQLite path for demo sessions (default under local/)")
    sv.set_defaults(fn=_cmd_serve)
    sbm = sub.add_parser("benchmark", help=IMPLEMENTED["benchmark"])
    sbm.add_argument("--data", choices=DATASETS, default="fixture")
    sbm.add_argument("--requests", type=int, default=500)
    sbm.add_argument("--warmup", type=int, default=50)
    sbm.set_defaults(fn=_cmd_benchmark)
    sf = sub.add_parser("freeze", help=IMPLEMENTED["freeze"])
    sf.add_argument("--data", choices=DATASETS, default="fixture")
    sf.add_argument("--force", action="store_true",
                    help="replace an existing freeze (refused once the locked test is opened)")
    sf.set_defaults(fn=_cmd_freeze)
    sft = sub.add_parser("final-test", help=IMPLEMENTED["final-test"])
    sft.add_argument("--data", choices=DATASETS, default="fixture")
    sft.add_argument("--confirm", action="store_true",
                     help="required: opens window D, which can only be done once")
    sft.add_argument("--force-rerun", metavar="REASON",
                     help="rerun after a completed or crashed attempt; reported as forced")
    sft.set_defaults(fn=_cmd_final_test)
    srp = sub.add_parser("report", help=IMPLEMENTED["report"])
    srp.add_argument("--data", choices=DATASETS,
                     help="default: ml-1m if its validation report exists, else fixture")
    srp.set_defaults(fn=_cmd_report)
    sd = sub.add_parser("trace", help=IMPLEMENTED["trace"])
    sd.add_argument("--profile", help="nova, juno or blank (default: all)")
    sd.set_defaults(fn=_cmd_trace)
    sub.add_parser("fixture", help=IMPLEMENTED["fixture"]).set_defaults(fn=_cmd_fixture)
    sub.add_parser("handcheck", help=IMPLEMENTED["handcheck"]).set_defaults(fn=_cmd_handcheck)
    a = ap.parse_args(argv)
    try:
        return a.fn(a)
    except DataError as e:
        print(f"error: {e}", file=sys.stderr)
        return 2
    except Exception as e:  # bundle problems get a clear message, not a traceback
        from reelshift.evaluation.locked import LockedTestError
        from reelshift.ranking.ranker import RankerError
        from reelshift.retrieval.bundle import BundleError

        if isinstance(e, (BundleError, RankerError, LockedTestError, FileNotFoundError)):
            print(f"error: {e}", file=sys.stderr)
            return 2
        raise


if __name__ == "__main__":
    raise SystemExit(main())
