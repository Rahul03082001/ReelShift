# ReelShift: a personalized movie feed that listens

[![CI](https://github.com/Rahul03082001/ReelShift/actions/workflows/ci.yml/badge.svg?branch=main)](https://github.com/Rahul03082001/ReelShift/actions/workflows/ci.yml)

ReelShift is a movie **recommendation system**. It is not a search engine: there is no query box.
Its input is a viewer's past ratings. Its output is an ordered list of movies the viewer has not
seen, each with an explanation of why it is there. The project asks two questions:

1. Can a personalized feed surface more movies a viewer will rate highly than a popularity list or
   a strong collaborative filter?
2. Can the feed respond to a change in taste ("usually sci-fi, but something funny tonight")
   without retraining?

The project is designed to be judged by evidence: a leakage-resistant chronological evaluation on
[MovieLens 1M](https://grouplens.org/datasets/movielens/1m/), with honest baselines, uncertainty
intervals and a strict separation between offline predictions, synthetic demos and real user
outcomes. A high movie rating is treated as a rating. It is never called a click, a view or a
conversion.

![ReelShift feed for the fictional viewer Nova, with "Comedy tonight" moving titles into the top 10](docs/img/reelshift-feed.png)

*The demo on its fictional catalog (`make screenshot`): Nova's usual science-fiction feed with
"Comedy tonight" at emphasis 0.5. Badges show where each title came from in the usual feed.*

> **Status: all five milestones are done.** The pipeline chosen on validation window C was
> frozen, then evaluated **once** on the locked test window D (2026-12-14 01:08 UTC,
> attempt 1, no reruns). Result: the served pipeline is **not distinguishable from
> popularity** on nDCG@10 (+0.0037, 95% CI [−0.0028, +0.0103]). It does recommend a far
> broader slice of the catalog. See [PROGRESS.md](PROGRESS.md) for exactly what has run, and
> [docs/decisions.md](docs/decisions.md) for why each design choice was made.

| Milestone | What | State |
| --- | --- | --- |
| 0 · Foundation | Environment, layout, fixtures, test harness, deterministic demo | ✅ Done |
| 1 · Evidence | MovieLens 1M adapter, validation, split manifest, time-aware examples, popularity / genre / item-CF / hybrid baselines, exact metrics, window-C report | ✅ Done (fixture and ml-1m, window C) |
| 2 · Personalization | PyTorch two-tower retrieval, exact index, fused retrieval, user-representation ablation, hard-miss diagnostics | ✅ Done (fixture and ml-1m, window C) |
| 3 · Ranking | XGBoost ranker fit on window B over the tower's candidates, ablations, taste-shift slice, C-only recommendation | ✅ Done (fixture and ml-1m, window C) |
| 4 · Serving | FastAPI service, idempotent feedback/undo, React UI with Popular / For you / Tonight, explanations, verified releases with rollback, fallbacks, load test, Playwright e2e | ✅ Done (fixture and ml-1m; Docker demo image verified, D54) |
| 5 · Release | Freeze, one-shot locked test, summary report, model card, demo/operations/interview docs, clean-copy verification | ✅ Done; locked test run once on ml-1m |

### Measured results (MovieLens 1M)

Validation window C (1,174 viewers) chose the pipeline. The locked test window D (1,326
viewers, evaluated once after the freeze) is the result of record.

| | nDCG@10, C | **nDCG@10, D (locked)** | Recall@100, D | Coverage@10, D |
| --- | ---: | ---: | ---: | ---: |
| Popularity (strongest baseline) | 0.1025 | **0.0708** | 0.321 | 0.040 |
| Item-to-item CF | 0.0734 | **0.0680** | 0.288 | 0.130 |
| Two-tower retrieval | 0.0984 | **0.0660** | 0.317 | 0.275 |
| **Two-tower → ranker_no_cf (served, frozen)** | 0.1052 | **0.0744** | 0.317 | 0.266 |

- **Primary, declared before D was opened:** served pipeline vs popularity, +0.0037,
  95% CI [−0.0028, +0.0103]. **Not distinguishable**, the same verdict as on C.
- **Where it measurably wins on D:**
  - over the tower's own order, +0.0084 [+0.0034, +0.0139];
  - over the item-CF/content/popularity hybrid, +0.0148 [+0.0073, +0.0219];
  - on breadth: coverage 0.266 vs 0.040, and 9.8% of slots outside the most popular 20%
    of titles vs 0%.
- **Within noise on D:** vs item-CF, +0.0064 [−0.0018, +0.0138].
- **Observation, not a decision:** a reorder of the same 100 candidates by popularity
  (`pool_popularity`) had the highest D score, 0.0753. Nothing was changed after reading D.
- **Latency:** 7.4 ms p95 at concurrency 4 on an Apple M4, HTTP included (local benchmark).
- **Full summary:** [reports/evaluation.md](reports/evaluation.md) and
  [reports/ml-1m/final_test_D.md](reports/ml-1m/final_test_D.md).

---

## Five-minute quickstart (fixture mode, no MovieLens needed)

Requirements: macOS or Linux, [uv](https://docs.astral.sh/uv/), `make`, and Node 24 for the
web UI. Everything runs on CPU. On macOS, XGBoost also needs the OpenMP library:
`brew install libomp` (see D43 in [docs/decisions.md](docs/decisions.md)).

```bash
make setup
```

```bash
make test
```

```bash
make demo
```

```bash
make web-setup && make web && make serve
```

- `make setup` creates `.venv` from the committed `uv.lock`: Python 3.12, NumPy, SciPy,
  PyTorch, XGBoost, FastAPI, pytest and ruff.
- `make test` runs 88 offline tests in about 20 seconds.
- `make demo` trains the small fixture models the first time (about 30 s), then runs the
  spec's demo script against the real API, checking every state change:

  ```text
  1. Start as a blank viewer
     For you -> popularity (fallback): No likes yet, so this is the popularity list, ...
       ok: with no likes the feed is the labelled popularity fallback
  2. Like three science-fiction titles
        1. Midnight Tide (1997)     More like Distant Ferry (1976)  [Two-tower candidate #2 of 100]
     overlap with Popular (same titles removed): 3/10
  3. Something funny tonight: Tonight = Comedy, strength 0.5
        2. Velvet Wager (1956)      Up from #12 in your usual feed: Comedy match (strength 0.50)
       ok: strength 0 returns the exact original list (IDs and order)
  4. Hide a title, refresh, undo, clear tonight
       ok: after undo the original order returns (fixed model)
  5. Switch to a different viewer
       ok: the two viewers get different feeds
  6. Evidence (aggregate reports; never measured on this demo)
  ```
- The last command builds the web UI and serves it at <http://127.0.0.1:8765>. `make e2e`
  runs the Playwright tests against it.

To run the full offline experiment on the fixture:

```bash
make prepare DATA=fixture
```

```bash
make baselines DATA=fixture
```

This writes [reports/fixture/baselines_C.md](reports/fixture/baselines_C.md). Every fixture
report is stamped **"NOT a research result"**: the data is invented and only proves the pipeline
works.

## Data-backed quickstart (MovieLens 1M)

Read the [GroupLens terms](https://files.grouplens.org/datasets/movielens/ml-1m-README.txt)
first. The data is for research use; do not redistribute it. Then fetch the archive (this is
an explicit opt-in; nothing downloads automatically):

```bash
make download-ml1m
```

```bash
make prepare DATA=ml-1m ARCHIVE=local/raw/ml-1m.zip
```

```bash
make baselines DATA=ml-1m
```

```bash
make train DATA=ml-1m
```

```bash
make retrieve-eval DATA=ml-1m
```

```bash
make ranker DATA=ml-1m
```

```bash
make validate DATA=ml-1m
```

What each command does:
- `make train` trains four two-tower variants on window A on CPU, about 100 s each on an
  Apple M4, and writes checksummed bundles to `local/ml-1m/models/`.
- `make retrieve-eval` scores them and the baselines on the same window-C decisions.
- `make ranker` fits three XGBoost rankers on window B, about 11 s.
- `make validate` writes the Milestone 3 leaderboard, ablations, taste-shift slice and
  recommendation to `reports/ml-1m/validation_C.md`.

To serve the MovieLens models locally (a blank start only; no MovieLens user can be chosen):

```bash
make release DATA=ml-1m && make serve DATA=ml-1m
```

```bash
make demo DATA=ml-1m && make benchmark DATA=ml-1m
```

Release (Milestone 5). `freeze` never reads window D. `final-test` opens it once and refuses
any rerun or any change since the freeze. `report` writes
[reports/evaluation.md](reports/evaluation.md), which stays validation-only until the test
has run:

```bash
make freeze DATA=ml-1m
```

```bash
make final-test DATA=ml-1m CONFIRM=1
```

```bash
make report
```

Without the archive, `make prepare DATA=ml-1m` stops with exit code 2 and says the gate is
pending. It never falls back to fixture numbers. Raw data, prepared arrays and per-decision
records stay in `local/` (git-ignored). Only aggregate metrics go to `reports/ml-1m/`.

`make help` lists every implemented command.

---

## How it works

```text
            ┌──────── offline (prepare, baselines, train, ranker, *-eval/validate) ───────┐
ml-1m.zip ─▶│ adapter ─▶ validate ─▶ profile ─▶ split manifest (A | B | C | D-locked)     │
 or fixture │  in-memory   dedupe /     counts,    global time cutoffs,                   │
            │  Latin-1     conflicts    ties       whole timestamps                       │
            │                                   │                                         │
            │            fit on A only ◀────────┘                                         │
            │   frozen catalog · genre vectors · popularity · item-CF similarities ·      │
            │   two-tower model (PyTorch, CPU) ─▶ checksummed bundle + exact item index   │
            │   fit on B: XGBoost ranker over the tower's top 100 (isolated fit process)  │
            │                                   │                                         │
            │  one decision per viewer in C ─▶ every system × 100 candidates ─▶ metrics   │
            │  (history strictly before t,      popularity / content / item-CF /  nDCG@10,│
            │   targets = next 5 groups)        hybrid / two-tower / fused      Recall@100│
            └──────────────────────────────────────────────────────── reports/<data>/ ────┘
                                                │ same functions
                                                ▼
              make serve / make demo: FastAPI + React feed (Popular · For you · Tonight)
```

### 1. Ingestion and validation (`src/reelshift/data/`)
- **Adapter** (`movielens.py`): parses `ratings.dat` (`user::movie::rating::timestamp`) and
  `movies.dat` (`movie::title::Genre|Genre`), decoding titles as Latin-1. The zip is read in
  memory and never extracted; unsafe member paths, corrupt CRCs and missing files are rejected.
  `users.dat` (demographics) is never read.
- **Validation** (`validate.py`): rejects malformed rows, out-of-range or half-step ratings,
  unknown movies and negative timestamps, each with a logged reason. Exact duplicate rows are
  removed. Two different ratings for the same movie at the same second are a conflict, and both
  rows are rejected; nothing is cherry-picked. Events are sorted by time, never by file order.
- **Profile and split** (`prepare.py`, `split.py`): writes `data_profile.json` (counts, rejection
  reasons, ties, genre coverage, sparsity). It also writes `split_manifest.json`, which holds
  global chronological cutoffs at 60 / 75 / 87.5% of events:

  | Window | Purpose |
  | --- | --- |
  | A (before T0) | Fit everything: catalog, popularity, genre vocabulary, similarities |
  | B [T0, T1) | Reserved for fitting the ranker (Milestone 3) |
  | C [T1, T2) | Validation: every comparison and choice is made here |
  | D (T2 onward) | **Locked test.** Code refuses to open it without explicit confirmation |

### 2. Time-aware evaluation examples (`evaluation/examples.py`)
Each viewer gets exactly **one** decision per window. It is the first moment they already have
at least 3 rated movies and at least 1 liked movie, judged only from *earlier* events. Ratings
at that same second are held out together. Targets are the movies they rate 4 or higher in their
next 5 rating sessions inside the window. Viewers with no history are scored as a separate cold
cohort. Tests show that adding or changing a later event cannot change an earlier history,
candidate list or score.

### 3. Baselines (`baselines/`)
| Method | Idea |
| --- | --- |
| Popularity | Distinct window-A viewers who rated the movie 4+ |
| Content | Cosine between L2-normalised genre vectors and the viewer's liked-genre centroid |
| Item-CF | Shrunk cosine on co-likes, `c/√(cᵢcⱼ) · c/(c+10)`, top 100 neighbours per movie, mean over liked movies |
| Hybrid | Reciprocal rank fusion (`Σ w/(60+rank)`) of the three; empty history falls back to popularity |

Every method returns exactly 100 unseen candidates (or every eligible movie, if fewer) and breaks
ties the same way. Every candidate records which sources produced it and at what rank, so an
explanation like "More like Solar Ferry" appears only when Solar Ferry actually contributed.

### 4. Two-tower retrieval (`retrieval/`)
- **Model** (`model.py`, about 159k parameters on ml-1m):
  - The *item tower* combines a 32-d learned movie embedding with a 32-d projection of its
    genres, then applies an MLP and normalises to 64-d.
  - The *user tower* averages those same item inputs over the viewer's last 50 liked movies
    and, separately, their last 5. It adds the genres of movies they rated low and their rating
    counts, then applies an MLP and normalises to 64-d.
  - There is no user ID, so a brand-new visitor who picks three movies can be scored.
- **Training** (`train.py`, `features.py`):
  - One row per rating session in window A. Features come strictly from earlier ratings.
  - The loss is in-batch sampled softmax with logQ popularity correction.
  - Negatives are masked if they are duplicates, same-session likes, already-liked movies, or
    movies nobody had rated yet at that time.
  - The epoch count is chosen on the last 10% of window A, then the model is refit on all of A.
- **Serving parity:** training rows and evaluation decisions go through one feature encoder; a
  test shows the tensors are bit-identical.
- **Bundle** (`bundle.py`): weights, a 915 KB float32 item matrix, ordered IDs and config, each
  checksummed. Loading refuses tampered files or a different catalog. Retrieval is an exact dot
  product with seen movies masked first.
- **Fused retrieval:** reciprocal rank fusion of tower, item-CF, genre and popularity.

### 5. Learned ranking (`ranking/`)
- **Pool:** the tower's top 100 unseen titles. Rerankers only reorder it, so Recall@100 is
  fixed by construction, and the validation runner asserts this for every decision.
- **Features** (`features.py`, 17 in all): tower score and rank; item-CF score, support and
  rank; genre score and rank; popularity; recent-genre and disliked-genre affinity; history
  length. Each source has an explicit "missing" default and a presence flag. All come from
  models frozen on window A, through the same function the feed calls.
- **Fit** (`ranker.py`): XGBoost `rank:ndcg`, one group per window-B decision. Groups with no
  target in the pool are counted and left out of fitting only. Rounds are chosen on the
  later 20% of B, then the model is refit on all of B.
- **Process isolation** (`xgb_fit.py`, `trees.py`): PyTorch and XGBoost cannot share a
  process on macOS. XGBoost therefore trains in a child process, and the feed scores the
  saved trees with a small NumPy evaluator. Every fit checks that the two agree on every
  training row.
- **Taste-shift slice:** viewers whose last 5 likes differ most in genre mix from their
  older likes. The threshold is set on B and frozen.

### 6. The product (`serving/`, `web/`)
- **API** (`api.py`, FastAPI, one process, no training): sessions, feed, feedback, undo,
  health, metrics and evidence. See [docs/api.md](docs/api.md).
- **Sessions:** an anonymous session lives in an HttpOnly cookie, and SQLite stores only the
  token's hash. Feedback events are idempotent, writes carry a state version, and undo
  applies to the latest action only (`state.py`).
- **Views** (`engine.py`): three views of the same viewer, all excluding the same seen and
  hidden titles:
  - **Popular.**
  - **For you:** tower → ranker.
  - **Tonight:** `(1 − a) · rank score + a · genre match` over the usual candidates plus a
    genre list. At `a = 0` it returns the exact usual list.
- **Explanations:** "More like X" only when removing X from the viewer's likes lowers that
  title's tower score. The ranker's ordering is described, not attributed.
- **Fallbacks:** popularity, always labelled with its reason (no likes, model unavailable,
  timeout or error).
- **Releases** (`release.py`): immutable, checksummed snapshots of the tower and ranker,
  verified before promotion. The server falls back to the previous known-good release, and
  `make rollback` recovers. See [docs/operations.md](docs/operations.md).
- **Web UI** (`web/`, React + TypeScript + Vite):
  - viewer switcher and seed picks;
  - ranked grid with original SVG artwork, comparison badges and an explanation panel;
  - Undo and Reset, and an Evidence tab that keeps MovieLens and demo numbers apart;
  - keyboard and mobile support.

### 7. Metrics (`evaluation/metrics.py`, `bootstrap.py`)
The metrics are nDCG@10 (primary), Recall@100 (retrieval), HitRate@10, Coverage@10,
Diversity@10, long-tail share, and a candidate-miss vs ranking-miss breakdown. All are computed
on the **same** decisions for every method. Differences carry paired 95% bootstrap intervals
(1,000 resamples over viewers, seed 42). The worked example from the spec (nDCG@3 ≈ 0.38685) is
asserted in the tests and in every report.

## Current results

### MovieLens 1M, validation window C (offline, predictive; locked test not opened)

1,000,209 ratings, 6,040 users. Publisher MD5 verified; 0 rows rejected. Fit on window A
(600,124 ratings before 2000-11-20). Evaluated on 1,174 positive-bearing decisions, one per
viewer, in C (2000-11-26 to 2000-12-17), with a 3,575-title catalog and 100 candidates per
method. Full report: [reports/ml-1m/baselines_C.md](reports/ml-1m/baselines_C.md).

| Method | Recall@100 | nDCG@10 | HitRate@10 | Coverage@10 |
| --- | ---: | ---: | ---: | ---: |
| popularity | 0.369 | **0.103** | 0.418 | 0.034 |
| content (genres) | 0.088 | 0.023 | 0.118 | 0.319 |
| item-CF | 0.320 | 0.073 | 0.319 | 0.179 |
| hybrid (RRF, equal weights) | 0.332 | 0.074 | 0.359 | 0.121 |

**Finding: popularity is the strongest baseline on this protocol.** Item-CF trails it by 0.029
nDCG@10 (95% CI [−0.038, −0.021]). The paired per-slice diagnostic shows why:

| Viewers' prior likes | Decisions | item-CF − popularity, nDCG@10 (95% CI) |
| --- | ---: | --- |
| 1–4 (mostly mid-signup) | 710 | −0.048 [−0.060, −0.035] |
| 5–19 | 57 | −0.022 [−0.056, +0.009] |
| 20+ | 407 | +0.003 [−0.009, +0.013] (tied) |

60% of decisions come from viewers rating during their signup session, where MovieLens shows
mostly popular titles, so popularity is very hard to beat there. For established viewers, item-CF
and popularity are statistically tied, and personalization covers about 5× more of the catalog.
The equal-weight hybrid is no better than item-CF (+0.0004, CI [−0.006, +0.006]).

So the bar for Milestone 2 was concrete: a two-tower model had to beat **popularity**, not
just item-CF. See [docs/decisions.md](docs/decisions.md) (D29, P1).

### Milestone 2 on MovieLens 1M: two-tower retrieval (window C, same 1,174 decisions)

Full report: [reports/ml-1m/retrieval_C.md](reports/ml-1m/retrieval_C.md).

| System | Recall@100 | nDCG@10 | HitRate@10 | Coverage@10 |
| --- | ---: | ---: | ---: | ---: |
| popularity | 0.369 | **0.103** | 0.418 | 0.034 |
| item-CF | 0.320 | 0.073 | 0.319 | 0.179 |
| **two-tower** | **0.397** | 0.098 | **0.435** | 0.229 |
| two-tower, long history only | 0.399 | 0.094 | 0.434 | 0.197 |
| two-tower, no logQ correction | 0.200 | 0.037 | 0.183 | 0.555 |
| two-tower, seed 43 | 0.399 | 0.094 | 0.430 | 0.233 |
| fused (tower + CF + genre + popularity) | 0.387 | 0.092 | 0.417 | 0.105 |

What the paired 95% intervals say:
- **The tower is the best candidate generator.** It puts more future likes in its top 100 than
  popularity (+0.028 Recall@100, CI [+0.010, +0.045]) and item-CF (+0.077, CI [+0.059,
  +0.097]).
- **On feed order it beats item-CF but ties popularity.** nDCG@10 is +0.025 vs item-CF (CI
  [+0.016, +0.034]) and −0.004 vs popularity (CI [−0.013, +0.004]). It does this while showing
  about 7× more distinct titles in its top tens. The coded selection rule therefore still picks
  popularity for feed order; the tower becomes the retrieval stage for the Milestone 3 ranker.
- **logQ correction is essential:** removing it costs 0.061 nDCG@10. **Recent-history
  pooling** shows no measurable gain on C (+0.004, CI spans zero), and a second seed agrees
  within noise.
- **Where it fails:** of the 233 decisions where the tower's top 100 holds no target at all,
  183 are heavy viewers (20+ likes) whose next picks are less popular titles. There, item-CF is
  slightly better. The two systems hit different viewers (260 tower-only vs 124 CF-only top-10
  hits), which is what a ranker can exploit.

See [docs/decisions.md](docs/decisions.md) D30–D39 for the design and these decisions.

### Milestone 3 on MovieLens 1M: learned ranking (window C, same 1,174 decisions)

Full report: [reports/ml-1m/validation_C.md](reports/ml-1m/validation_C.md). Every reranker
below reorders the same 100 tower candidates; the no-recent variant uses the long-only tower.

| System | nDCG@10 | HitRate@10 | Coverage@10 | Long-tail@10 |
| --- | ---: | ---: | ---: | ---: |
| popularity | 0.1025 | 0.418 | 0.034 | 0.000 |
| tower order (no reranking) | 0.0984 | 0.435 | 0.229 | 0.101 |
| fusion order of the pool (no-learning reference) | 0.0912 | 0.411 | 0.123 | 0.005 |
| **XGBoost ranker** | 0.1075 | 0.459 | 0.181 | 0.066 |
| ranker without item-CF features | 0.1052 | 0.456 | 0.215 | 0.098 |
| ranker without recent history | **0.1090** | **0.464** | 0.117 | 0.054 |

What the paired 95% intervals say:
- **The learned ranker beats every no-learning order of the same pool:** +0.009 over the
  tower's order and +0.016 over fusion order.
- **It still ties plain popularity overall** (+0.005, CI [−0.002, +0.012]). The gain is
  concentrated in newer viewers: with 1–4 prior likes it is +0.012 (CI [+0.005, +0.020];
  n = 710), and with 20+ likes it is a tie.
- **The ablations are flat:** removing item-CF features or recent history changes nothing
  measurable. Recent-history pooling does not help on the taste-shift slice either
  (n = 110).
- **Recommendation:** the coded selection rule picks **tower → ranker without item-CF
  features**. It ties the best variant, shows about 6× more of the catalog than popularity
  and needs no item-CF model at serving time. It is, however, *also* statistically tied with
  popularity (+0.003, CI [−0.004, +0.009]). Whether it really beats popularity is left to
  the single locked-test run in Milestone 5. D45 explains this, including a post-hoc change
  to the rule's candidate list.

### Milestone 4: service latency (MovieLens 1M models, local)

Full report: [reports/ml-1m/benchmark.md](reports/ml-1m/benchmark.md). Setup: Apple M4,
one uvicorn worker, HTTP over loopback included. 40 sessions (25% cold), 50 warm-up
requests, then 500 measured requests at each concurrency.

| Concurrency | p50 | p95 | p99 | Throughput | Failures |
| ---: | ---: | ---: | ---: | ---: | ---: |
| 1 | 2.4 ms | 2.5 ms | 2.7 ms | 510 req/s | 0 |
| 4 | 6.2 ms | 7.4 ms | 11.2 ms | 804 req/s | 0 |

Warm personalized requests at concurrency 4 have a p95 of 7.6 ms, against the spec's
150 ms target. Throughput barely grows with concurrency because one Python worker is
mostly serialised (D53). This is a single-machine measurement, not a capacity claim.

### Fixture (synthetic, not a research result)

The fixture only shows the pipeline produces deterministic numbers. On it, item-CF leads
(nDCG@10 0.301 vs popularity 0.180, 184 decisions). It is invented data, so the contrast with
MovieLens is expected and says nothing about real viewers. Reports:
[reports/fixture/baselines_C.md](reports/fixture/baselines_C.md) and
[reports/fixture/retrieval_C.md](reports/fixture/retrieval_C.md) and
[reports/fixture/validation_C.md](reports/fixture/validation_C.md).

## Repository layout

```text
README.md  PROGRESS.md  Makefile  pyproject.toml  uv.lock
configs/default.toml        every protocol constant (seed, cutoffs, budget, k, CF params)
src/reelshift/
  data/                     adapter, validation, fixture generator, split manifest, catalog/history
  baselines/                popularity, content, item-CF, RRF hybrid, shared ranking contract
  retrieval/                two-tower model, training rows + shared encoder, training, bundles
  ranking/                  pool features, XGBoost fit (isolated process), NumPy tree scorer
  evaluation/               decisions, metrics, bootstrap, baseline + retrieval runners/reports
  serving/                  API, feed engine, session state, releases, scripted demo, benchmark
  cli.py                    `python -m reelshift <command>`; `make help` lists them all
web/                        React + TypeScript UI (Vite) and Playwright e2e tests
tests/                      88 tests: data, split/leakage, baselines (hand-worked), metrics,
                            report, two-tower, ranking, serving, release protocol, hygiene
scripts/clean_copy_check.sh `make clean-copy`: verify the quickstart from a clean copy
Dockerfile                  fixture-only demo image: `docker build -t reelshift-demo .`,
                            then `docker run --rm -p 8765:8765 reelshift-demo` (D54)
fixtures/                   original fictional data only (see fixtures/README.md)
reports/{fixture,ml-1m}/    aggregate reports only (JSON + Markdown); no MovieLens rows
reports/{metrics.json,evaluation.md}  ml-1m summary from `make report`
docs/                       decisions, architecture, api, operations, model card, demo,
                            interview, résumé evidence; img/ (README screenshot)
local/                      git-ignored: raw archives, prepared arrays, per-decision records
```

## Testing

`make check` runs ruff and pytest. The tests cover:
- **Data:** Latin-1 titles, non-contiguous IDs, shuffled file order, every rejection reason,
  unsafe or corrupt archives, publisher-MD5 verification, and byte-identical fixture regeneration.
- **Leakage:** whole-timestamp windows, one decision per viewer, history strictly before
  decision time, a later event that cannot change earlier outputs, D-window changes that cannot
  reach the fitted models, and the D window refused outright.
- **Baselines:** hand-computed popularity, CF similarities, content cosine and RRF scores;
  brute-force agreement for top-k with ties; seen-item exclusion; honest short lists; the
  empty-history fallback.
- **Metrics and report:** the spec's worked example, misses scoring zero, duplicates raising, a
  seeded bootstrap, end-to-end reproducible reports, and the CLI refusing D and missing archives.
- **Two-tower:** padding invariance; negative-mask rules; bit-identical train/serve features;
  training rows unaffected by changes after T0; a tiny overfit with finite gradients; export/load
  parity; exact retrieval vs brute force; checksum and catalog-mismatch rejection with recovery;
  bit-identical retraining; and an end-to-end `retrieve-eval`.
- **Ranking:**
  - The tree evaluator's split semantics, including ties and missing values, against a
    hand-built tree.
  - XGBoost and PyTorch never loaded in one process.
  - Identical-label groups counted and excluded from fitting only; NumPy-vs-XGBoost parity;
    byte-identical refits; a refusal with no files left behind when B is too thin.
  - The taste-shift measure, hand-worked.
  - Features equal to the serving path, with explicit missing defaults; rerankers that only
    reorder.
  - Ranker bundle checksum and tower-mismatch rejection.
  - An end-to-end `validate` that refuses window D.
- **Serving (`tests/test_serving.py`):**
  - Duplicate, conflicting and stale feedback events.
  - Undo: latest only, idempotent, and restoring the exact order.
  - Reset and session isolation; expiry and hashed tokens; the HttpOnly/SameSite cookie;
    cross-origin writes refused.
  - Input validation (k, mode, genre, strength including NaN).
  - Tonight at `a = 0` identical to For you.
  - Stable explanations that name only a real like.
  - Timeout and model-error fallbacks.
  - A bad release refused, then forced live, served as degraded from the previous release,
    and recovered by rollback.
  - No release → labelled popularity only.
- **Release protocol (`tests/test_release_protocol.py`):**
  - The locked test refuses without confirmation or a freeze.
  - Freeze refuses a window-C choice made by other code, config or data, and never builds
    window-D decisions.
  - The test runs once; a rerun needs a reason and is labelled.
  - It refuses after any change to data, config, code or a frozen file, or an extra file.
  - A crash after opening still counts as opened.
  - The report stays validation-only until D is opened.
  - The served release is checked against the champion.
- **Release hygiene (`tests/test_release_hygiene.py`):**
  - Every relative link and documented `make` target exists.
  - No MovieLens rows, archives, model files or large files are present.
  - Reports are aggregate-only, and there are no secret-shaped strings.
- **UI (`web/e2e`, Playwright):** blank start, three likes, compare, Tonight, emphasis 0
  restoring the order, clear, hide and undo, profile change and isolation, keyboard
  controls, the Evidence labels, and the mobile layout.

CI (`.github/workflows/ci.yml`) runs the same offline checks on Linux in fixture mode, including small
`make train`, `retrieve-eval`, `ranker` and `validate` smoke runs, `make demo`, the
Playwright suite, and the full freeze → final-test → report protocol on the synthetic
fixture, so a green build says nothing about MovieLens.

## Data, rights and citation

The fixture's titles, viewers and ratings are original and fictional. MovieLens data is never
committed. Cite: F. Maxwell Harper and Joseph A. Konstan. 2015. *The MovieLens Datasets: History
and Context.* ACM TiiS 5(4). <https://doi.org/10.1145/2827872>. ReelShift is not affiliated with
or endorsed by GroupLens.

## Further reading in this repo
- [docs/decisions.md](docs/decisions.md): every design decision, why it was made, and its cost
- [docs/architecture.md](docs/architecture.md): module map and data flow
- [docs/api.md](docs/api.md) and [docs/operations.md](docs/operations.md): API contract and
  promotion, rollback, the locked-test commands, and what to do about stale artifacts,
  empty feeds and slow requests
- [reports/evaluation.md](reports/evaluation.md) and [reports/metrics.json](reports/metrics.json):
  the ml-1m summary (validation-only until the locked test runs)
- [docs/model-card.md](docs/model-card.md): intended use, what is learned, blind spots, bias
- [docs/demo.md](docs/demo.md): the 60–90 second demo script
- [docs/interview.md](docs/interview.md) and [docs/resume-evidence.md](docs/resume-evidence.md):
  evidence-backed answers, and claims mapped to commands and artifacts
- [PROGRESS.md](PROGRESS.md): commands run, real outputs, failures, next step
- [ReelShift_Build_Prompt.md](ReelShift_Build_Prompt.md): the full specification
