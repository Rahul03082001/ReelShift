# Architecture note (Milestones 0–5)

## Principles
1. **One code path.** The demo and the offline evaluation call the same `Recommender.recommend`
   on the same fitted objects. No serving-only feature code exists to drift.
2. **Fit on A, decide on C, never touch D.** Fitting functions assert their input ends before
   `T0`. The decision builder refuses D.
3. **Deterministic by construction.** Seed 42 for every RNG, a total order on every ranking
   (`score desc, tiebreak asc`), a byte-identical fixture regeneration test, and a stable
   manifest hash.
4. **Local by default.** Row-level data and records live in `local/` (git-ignored). Only
   aggregates are written to `reports/`.

## Module map

| Module | Responsibility | Key objects |
| --- | --- | --- |
| `config.py` | Load `configs/default.toml`, seed RNGs, hashing, paths | `Config`, `code_revision()` |
| `data/movielens.py` | Parse `::` files; safe in-memory zip reading | `RawData`, `Movie`, `DataError` |
| `data/validate.py` | Rejections, dedupe, conflicts, canonical time order | `CleanData` |
| `data/split.py` | Quantile cutoffs, window assignment, manifest | `build_manifest`, `WINDOWS` |
| `data/prepare.py` | Orchestrate ingest → profile → manifest → snapshot | `Prepared`, `prepare`, `load_prepared` |
| `data/catalog.py` | A-only frozen catalog; point-in-time histories | `Catalog`, `History`, `model_inputs` |
| `data/fixture.py` | Deterministic fictional data generator | `generate`, `write` |
| `baselines/base.py` | Ranking contract (mask before select, tie-break) | `Recommender`, `RankedList` |
| `baselines/simple.py` | Popularity, genre content | `Popularity`, `Content` |
| `baselines/itemcf.py` | Blocked shrunk-cosine top-N similarity | `ItemCF` |
| `baselines/hybrid.py` | RRF fusion with provenance | `Hybrid` |
| `baselines/registry.py` | Fit everything on A with leakage asserts | `fit_catalog`, `fit_baselines` |
| `retrieval/features.py` | A-only training rows as offsets; the one `UserContext` → tensor encoder; negative masks; logQ | `TrainRows`, `encode_contexts`, `negative_mask` |
| `retrieval/model.py` | Two-tower network and in-batch loss | `TwoTower`, `in_batch_loss` |
| `retrieval/train.py` | Early stop on an A holdout, refit on A, export variants | `train_variant`, `train_all` |
| `retrieval/bundle.py` | Checksummed bundle, catalog-match checks, exact retriever | `load_bundle`, `TowerRetriever` |
| `ranking/features.py` | 17 pool features from frozen A models via the serving path; RRF reference | `pool_features`, `FEATURES`, `rrf_scores` |
| `ranking/ranker.py` | B-only groups, isolated fit, parity check, bundle, `PoolReranker`, taste-shift TVD | `train_rankers`, `load_ranker`, `PoolReranker` |
| `ranking/xgb_fit.py` | XGBoost fit in a child process (never imports torch) | `fit` |
| `ranking/trees.py` | NumPy scorer for the saved XGBoost JSON trees | `TreeEnsemble` |
| `evaluation/run_validation.py` | M3 leaderboard, ablations, taste-shift slice, selection on C | `run` |
| `evaluation/run_retrieval.py` | Towers + fused vs baselines on C; selection rule; hard misses | `run` |
| `evaluation/examples.py` | One decision per viewer per window | `Decision`, `build_decisions` |
| `evaluation/metrics.py` | Exact metrics | `ndcg_at_k`, `recall_at_k`, … |
| `evaluation/bootstrap.py` | Paired bootstrap | `paired_bootstrap` |
| `evaluation/run_baselines.py` | Evaluate on C, write the JSON + Markdown report | `run` |
| `serving/release.py` | Immutable checksummed releases, CURRENT/PREVIOUS, verify, rollback | `create_release`, `promote`, `load_serving`, `rollback` |
| `serving/state.py` | SQLite sessions and idempotent events, versions, undo, expiry | `StateStore` |
| `serving/engine.py` | Popular / For you / Tonight, explanations, fallbacks, timings | `FeedEngine` |
| `serving/api.py` | FastAPI app: routes, cookie, origin check, metrics, static UI | `create_app` |
| `serving/scripted_demo.py` | `make demo`: the spec's demo script with assertions | `run` |
| `serving/benchmark.py` | `make benchmark`: HTTP load test and report | `run` |
| `serving/demo.py` | `make trace`: the Milestone 1 CLI baseline trace | `run_demo` |
| `web/src/` | React UI: `App.tsx`, `Evidence.tsx`, `Poster.tsx`, typed `api.ts` | |

## Artifacts

| Path | Written by | Contents | Public? |
| --- | --- | --- | --- |
| `local/<data>/prepared/events.npz` | prepare | Validated, time-sorted events | No |
| `local/<data>/prepared/split_manifest.json` | prepare | Cutoffs, counts, input hash, config digest | Aggregate |
| `local/<data>/prepared/data_profile.json` | prepare | Counts, rejections, ties, coverage | Aggregate |
| `local/<data>/prepared/ingestion.json` | prepare | Source path, SHA-256, publisher checksum, time | Local |
| `local/<data>/prepared/rejected_rows.jsonl` | prepare | Line numbers and reasons | No |
| `local/<data>/runs/baselines_C/per_decision.jsonl` | baselines | Per-decision metrics, no viewer IDs | No |
| `reports/<data>/baselines_C.{json,md}` | baselines | Leaderboard, slices, bootstrap, cold start | Yes |
| `local/<data>/models/<variant>/` | train | `model.pt`, `item_matrix.npy`, `item_ids.npy`, `bundle.json` (checksums) | No |
| `reports/<data>/tower_training.json` | train | Curves, chosen epochs, params, runtime, peak RSS | Yes |
| `reports/<data>/retrieval_C.{json,md}` | retrieve-eval | All systems on C, bootstrap, fusion, hard misses, selection | Yes |
| `local/<data>/models/ranker*/` | ranker | `ranker.json` (XGBoost trees), `bundle.json` (checksum, pool bundle ID, taste threshold) | No |
| `reports/<data>/ranker_training.json` | ranker | B group counts, rounds, gain, parity, threshold | Yes |
| `local/<data>/releases/<id>/` | release | Copied tower + ranker bundles, `release.json` with every file's SHA-256 | No |
| `local/<data>/releases/{CURRENT,PREVIOUS}` | release, rollback | Pointers to release IDs | No |
| `local/<data>/serving/state.sqlite3` | serve | Demo sessions (hashed tokens) and like/hide events | No |
| `reports/<data>/benchmark.{json,md}` | benchmark | Latency percentiles, stages, machine, model version | Yes |
| `local/<data>/frozen/` | freeze, final-test | Frozen model copies, `manifest.json`, `final_test_attempts.json`, per-decision D records | No |
| `reports/<data>/frozen_manifest.json` | freeze | Champion, comparators, planned comparisons, hashes (no paths) | Yes |
| `reports/<data>/final_test_D.{json,md}` | final-test | Locked-test leaderboard and planned comparisons | Yes |
| `reports/{metrics.json,evaluation.md}` | report | ml-1m summary (fixture: `reports/fixture/`) | Yes |
| `reports/<data>/validation_C.{json,md}` | validate | M3 leaderboard, ablations, slices, win/loss aggregates, selection | Yes |

## Where later milestones plug in
- **M2 (done)** added `retrieval/`. `TowerRetriever` implements the same `Recommender`
  interface (plus an optional `UserContext`), so the runner and metrics were reused unchanged,
  and `fused` is the existing `Hybrid` with the tower as a fourth source.
- **M3 (done)** added `ranking/`. It fits on B decisions and reorders the tower's fixed
  100-candidate pool. One process rule now holds: **XGBoost and PyTorch never share a process**
  (two OpenMP runtimes abort on macOS). Fitting runs in `xgb_fit.py`; everything that serves
  or evaluates scores trees with `trees.py`. A ranker bundle names the tower bundle it was fit
  on, and loading refuses a mismatch.
- **M4 (done)** added the FastAPI service and the React UI. The API loads one verified release
  (tower plus `ranker_no_cf`, D45) and calls `TowerRetriever` and `PoolReranker`, the same
  objects validation scores. The request path is:
  1. The cookie selects the session (`state.py`).
  2. `engine.context` builds a `UserContext` from the profile likes plus applied events;
     hides are added to `seen`.
  3. The tower returns its top 100.
  4. `pool_features` computes the features and the tree ensemble orders the pool.
  5. The leave-one-out explanation runs on the top k.
  6. The response goes out as JSON.

  Each stage is timed into `timings_ms`.
- **M5 (done, test not opened)** adds the release protocol:
  - `evaluation/locked.py`: `freeze`, `verify_frozen` and `final_test`.
  - `evaluation/final_report.py`: `make report`.
  - `build_systems`, `taste_shift_slices` and `check_recall_invariance` were pulled out of
    `run_validation.py`, so the locked test scores systems through exactly the validation
    code. Re-running validation afterwards reproduced every number.

  Frozen artifacts live in `local/<data>/frozen/`; public aggregates are
  `reports/<data>/frozen_manifest.json`, `final_test_D.{json,md}` (once opened),
  `reports/metrics.json` and `reports/evaluation.md`.
