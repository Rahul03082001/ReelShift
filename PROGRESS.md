# ReelShift progress record

Newest checkpoint first. Older checkpoints are kept unchanged as history.

## Checkpoint: CI status badge in the README (2026-12-14)

- **Added** a badge under the README title. It shows the latest `ci.yml` result on `main`
  (`badge.svg?branch=main`, so runs on other branches don't change it) and links to the
  workflow's run history.
- **Result:** commit `687a60d`. CI run 49205442571 passed every step in 2m26s, and the
  badge on GitHub reads "passing".

---

## Checkpoint: CI actions moved to Node 24 (2026-12-14)

- **Problem:** every CI run warned "Node.js 20 is deprecated". `actions/checkout@v4`,
  `actions/setup-node@v4` and `astral-sh/setup-uv@v5` target Node 20; GitHub was forcing
  them onto Node 24. `actions/upload-artifact@v4` (failure-only step) also targets Node 20.
- **Fix** in `.github/workflows/ci.yml`, with each version checked against the action's own
  `action.yml` (`runs.using: node24`):

  | Action | Before | After |
  | --- | --- | --- |
  | `actions/checkout` | v4 | v7 |
  | `actions/setup-node` | v4 | v7 |
  | `actions/upload-artifact` | v4 | v7 |
  | `astral-sh/setup-uv` | v5 | v10.4.2 |

  setup-uv publishes no floating `v10` tag, so it is pinned to the exact release and must be
  bumped by hand.
- **Breaking changes reviewed** in the release notes; none apply here:
  - GitHub-hosted runners meet the new minimum runner version.
  - setup-uv's cache defaults and `activate-environment` changes don't matter, because
    `make setup` builds `.venv` and every step calls `.venv/bin/python`.
- **Result:** commit `3285887`; CI run 49196222464 passed every step in 2m15s, with no
  warnings.

---

## Checkpoint: public release on GitHub (2026-12-14)

- **The repository is public:** <https://github.com/Rahul03082001/ReelShift>. Anyone can
  view it without signing in.
- **History scrubbed before publishing.** Both commits were rewritten to drop three
  machine-specific details:
  - the local drive path in `.claude/launch.json`, now the relative `.venv/bin/python`;
  - the name of another local Colima profile;
  - a mention of an SSH tunnel on port 8000.

  Authorship is unchanged: a single author on the GitHub noreply address. The rewritten
  `main` (`0f84130`, `da62a0b`) was force-pushed.
- **Old CI runs deleted:** the two runs that pointed at the replaced commits are gone,
  including run 49191940996 cited below.
- **CI:** the only remaining run, on `da62a0b`, passed every step (run 49194516890).
- **Published content:** no MovieLens data, model files or per-viewer records; only
  aggregate reports (`tests/test_release_hygiene.py` checks this).

---

## Checkpoint: first CI run on GitHub (2026-12-14)

- The project was pushed to the private repository `Rahul03082001/ReelShift`.
- **The first CI run (Linux, fixture only) passed every step except `make e2e`.** That
  includes setup, lint, 88 tests, train, ranker, validate, release, demo, and the
  freeze → final-test → report protocol.
- **One Playwright test failed** (run 49191940996). The test liked the first three seed
  picks, two of which are comedies. CI's Linux-trained fixture model then put only
  comedies in the usual top 10, so "Comedy tonight" correctly moved nothing, and the
  assertion that something moves failed. Locally the same likes gave 9 of 10 comedies:
  the test only passed by a margin of one title.
- **Fix (test only; no product or `src/` change, so the frozen manifest stays valid):**
  - The test now likes three non-comedy Sci-Fi seed picks, as the demo script says.
  - It picks a Tonight genre that is absent from the usual top 10 (Comedy when possible),
    so movement is guaranteed by the blend formula, whatever the trained model.
  - CI now uploads Playwright traces when a test fails.
  - Local `make e2e`: 5 passed.

---

## Checkpoint: Locked test opened on MovieLens 1M (2026-12-14)

**Status:** the project is complete. The owner explicitly asked to open window D ("Yes,
open window D").

### Before the run
- `local/ml-1m/frozen/` held only `manifest.json` and `models/`: no attempt file, so D had
  never been opened.
- The current code revision (`src-aa56ff0bea273d5c`) matched the frozen manifest.

### Commands run, with real output

```text
$ make final-test DATA=ml-1m CONFIRM=1      (attempt 1, opened 2026-12-14T01:08:53Z, 15.6 s)
  1326 evaluable decisions in D; champion ranker_no_cf
  popularity 0.0708 · itemcf 0.0680 · tower 0.0660 · fused 0.0732 · ranker_no_cf 0.0744
  PRIMARY nDCG@10 ranker_no_cf - popularity: +0.0037 95% CI [-0.0028, +0.0103]
$ make report                               -> reports/evaluation.md: "final: locked test opened"
$ make demo DATA=ml-1m                      -> Evidence step shows the locked result; all ok
$ make final-test DATA=ml-1m CONFIRM=1      -> refused: "already opened ... must not be rerun"
$ make check                                -> 88 passed
```

### Result (D59)

The served pipeline is **not distinguishable from popularity** on nDCG@10, the same verdict
as on C. It does beat:
- the tower's own order: +0.0084 [+0.0034, +0.0139];
- the hybrid: +0.0148 [+0.0073, +0.0219].

It is within noise of item-CF: +0.0064 [−0.0018, +0.0138]. Its coverage@10 is 0.266, vs
0.040 for popularity.

`pool_popularity` scored highest on D (0.0753). This is reported, not acted on: nothing was
changed after D was read.

### Updated
- **Docs:** README results and status, `docs/model-card.md`, `docs/resume-evidence.md`
  (the "improved over popularity" bullet is marked as not supported), `docs/interview.md`,
  `docs/demo.md`, decisions D59 and P6.
- **Reports:** `reports/metrics.json` and `reports/evaluation.md`.

No code or config changed, so the frozen manifest, the report and the code remain
consistent.

### Next command
None is required. Optional follow-ups are the online experiment design in
`reports/evaluation.md` (needs real users) and a second ranker seed. A new model would need
a new release ID and cannot inherit this locked-test result.

---

## Checkpoint: Milestone 5 (Release) (2026-12-13)

**Status:**
- **Built and verified:** freeze, the one-shot locked test, the summary report and the
  release docs. The quickstart was verified from a clean copy.
- **ml-1m is frozen but the locked test window D has not been opened.** The spec runs it
  "only when explicitly requested", so it waits for the owner's go-ahead.
- **The fixture ran the full protocol.** Its data is synthetic.

Code revision `src-aa56ff0bea273d5c`, config `b043472127d85e5b`.

### Commands run, with real output

```text
$ make check                         -> ruff clean; 88 passed (13 new)
$ make baselines / retrieve-eval / validate   (fixture and ml-1m, after the M5 code)
                                     -> every leaderboard, bootstrap interval and selection
                                        identical to the M1-M3 reports; only the code
                                        revision changed
$ make final-test                    -> "refusing: ... needs CONFIRM=1" (exit 2)
$ make freeze                        -> fixture champion itemcf; 12 comparators; 14 files
$ make final-test CONFIRM=1          -> fixture D: 150 decisions; itemcf vs popularity
                                        nDCG@10 +0.1311 [+0.0882, +0.1717] (synthetic)
$ make final-test CONFIRM=1  (again) -> "already opened ... must not be rerun" (exit 2)
$ make freeze DATA=ml-1m FORCE=1     -> champion ranker_no_cf; manifest c8f4559f4a8ed535;
                                        served release matches champion: True;
                                        "window D was not read"
$ make report                        -> reports/evaluation.md, "validation-only: the locked
                                        test window D has not been opened"
$ make demo DATA=ml-1m               -> all checks ok; Evidence step reports D unopened
$ make e2e                           -> 5 passed
$ make screenshot                    -> docs/img/reelshift-feed.png (fictional data)
$ make clean-copy                    -> 125 files, 2.6 MB copied without local/; setup,
                                        check (88 passed), demo, e2e (5 passed) and
                                        report all ran; "PASS"
```

### What was built
- **`evaluation/locked.py`:**
  - `freeze`: models copied and checksummed; manifest of data hash, config, code, champion,
    comparators and planned comparisons; refuses a stale C choice.
  - `verify_frozen`.
  - `final_test`: needs confirmation; checks the manifest; records the attempt before D
    is read; refuses reruns unless a reason is given, then labels them.
- **`evaluation/final_report.py`:** `make report`. Covers the data, protocol, every
  window-C system, selection, freeze, locked test (when opened), latency, failure analysis,
  the online-experiment design and provenance.
- **Shared validation code:** `run_validation.py` now exposes `build_systems`,
  `taste_shift_slices` and `check_recall_invariance`, so the locked test uses the
  validation code path.
- **Locked-test status in the product:** the Evidence tab and `make demo` show whether
  the locked test has been opened, and its result once it has.
- **Make:** `freeze`, `final-test`, `report`, `screenshot` and `clean-copy`. CI runs the
  fixture protocol.
- **Docs:**
  - new: `docs/model-card.md`, `docs/demo.md`, `docs/interview.md`,
    `docs/resume-evidence.md`;
  - `docs/operations.md`, which absorbed the runbook and adds promotion and the
    locked-test procedure;
  - decisions D55–D58.

### Failures hit and fixed
1. **Systems came back in a different order** from the declared comparators, so the freeze
   refused. The set is now checked, and the systems are put in the declared order.
2. **The served-release check read the wrong `release.json` keys,** so it always said "no
   match". A test now builds a real release. After the fix, ml-1m shows a match.
3. **The report header repeated "FIXTURE",** printed cutoffs as a Python dict, and ran the
   caveats into the target line. Fixed.
4. **Two unsupported doc claims were caught while checking the docs:**
   - "58% of primary decisions were cold": it is 711 of 1,223 *viewers*, scored
     separately.
   - The model card implied CIs for `ranker_no_cf` vs item-CF and vs the tower that
     validation never computed.

   Both corrected.

Fixes 1–3 changed `src/`, so the code revision changed each time. Validation was re-run
each time with identical numbers. ml-1m was re-frozen with `FORCE=1`, which is allowed
before D is opened. The fixture's freeze and locked test were deleted and redone twice;
this is recorded in D55, and it is acceptable only because the fixture is synthetic.

### Limitations
- **The locked test on ml-1m has not been run,** so there is no locked result yet, and
  none of the README's numbers are test numbers.
- **The ranker has only one seed.** The tower's second seed moves nDCG@10 by about
  0.004, the same size as several reported differences.
- **The Docker image was built before Milestone 5** and was not rebuilt.
- **Not a git repository,** so CI has never run.
- **Any future edit under `src/` or to the config** makes the freeze stale. `final-test`
  will then refuse until `make validate DATA=ml-1m` and `make freeze DATA=ml-1m FORCE=1`
  are re-run.

### Next command (only on the owner's explicit request; it can be run once)

```bash
make final-test DATA=ml-1m CONFIRM=1
```

```bash
make report
```

---

## Checkpoint: Milestone 4 (Serving) (2026-12-13)

**Status:** Milestone 4 gate **passed**. `make demo`, `make e2e` and `make benchmark` run real
code and verify state changes and model integrity, on the fixture and on ml-1m (no e2e on
ml-1m). The containerised fixture demo builds and passes its checks (D54). Window D is
still unopened. Machine: Apple M4, macOS, Python 3.12.13, Node 24.14.0, FastAPI 0.168.0,
React 19.3.1, Vite 7.3.8, TypeScript 5.9.3, Playwright 1.64.0. Code revision
`src-5cf792999c8cc5a8`.

### Commands run, with real output

```text
$ uv lock && uv sync --locked      -> + fastapi 0.168.0, uvicorn 0.56.0, httpx 0.29.0
$ cd web && npm install            -> 71 packages; @playwright/test pinned to 1.64.0
$ make release                     -> r-fdd5a78f13 (tower -> ranker_no_cf) verified, CURRENT
$ make release DATA=ml-1m          -> r-82dfbdbba9 (tower 6dfbaba19e77, ranker a0046f13c5be)
$ make check                       -> ruff clean, 75 passed in 15.5 s
$ make e2e                         -> UI type-checked and built; 5 Playwright tests passed
                                      (4 desktop + 1 mobile), 3.7 s
$ make demo                        -> 6 steps, every check "ok"; "Demo complete"
$ make demo DATA=ml-1m             -> same 6 steps on MovieLens models; "Demo complete"
$ make benchmark DATA=ml-1m        (HTTP over loopback included; 50 warm-up requests)
  concurrency 1: 500 requests, p50 2.37 ms, p95 2.54 ms, p99 2.65 ms, 509.7 req/s, failures 0
  concurrency 4: 500 requests, p50 6.22 ms, p95 7.39 ms, p99 11.19 ms, 803.8 req/s, failures 0
  warm personalized p95 at concurrency 4: 7.55 ms (spec target < 150 ms: met)
  server startup incl. model load + release verification: 2.63 s
$ make benchmark                   (fixture)
  concurrency 1: p95 2.29 ms; concurrency 4: p95 15.48 ms, p99 20.37 ms; failures 0
$ make verify-release [DATA=ml-1m] -> {"status": "ready", "problems": []}
$ colima start                     -> default profile (Docker 29.2.1); another local Colima profile untouched
$ docker build -t reelshift-demo . -> ok; fixture release r-15eb498cbb verified in the build; 2.6 GB
$ docker run -p 127.0.0.1:8766:8765 reelshift-demo
                                   -> healthy; UI 200; ready; personalized feed; a=0 identical;
                                      cross-origin write 403; in-container demo 17/17 ok
```

### What was built
- **`serving/`:**
  - `api.py`: FastAPI routes, cookie, origin check, aggregate metrics, evidence, static UI.
  - `engine.py`: Popular, For you and Tonight; leave-one-out explanations; fallbacks with
    a timeout; stage timings.
  - `state.py`: SQLite sessions, idempotent events, versions, latest-only undo, expiry,
    hashed tokens.
  - `release.py`: immutable releases, verify before promote, CURRENT/PREVIOUS fallback,
    rollback.
  - `scripted_demo.py` and `benchmark.py`.
- **`web/`:** React + TypeScript UI with original SVG artwork, an explanation panel,
  comparison badges, Tonight controls, Undo and Reset, an Evidence tab, keyboard and mobile
  support; 5 Playwright tests.
- **CLI and Make:** `release`, `rollback`, `verify-release`, `pipeline`, `serve`,
  `web-setup`, `web`, `e2e`, `demo` and `benchmark`. The Milestone 1 trace moved to
  `make trace`.
- **Code changes:**
  - `PoolReranker.rank` reports feature and ranking time.
  - `pool_features` accepts the tower list the server already computed. Validation output
    is unchanged, because it uses the same code path with the default argument.
- **Docs and CI:**
  - `docs/api.md` and `docs/operations.md`; decisions D46–D54.
  - `Dockerfile` and `.dockerignore`.
  - CI now also runs `release`, `verify-release`, `demo` and the Playwright suite.
- **Tests:** 21 new in `tests/test_serving.py`. The quick fixture models moved to a shared
  conftest fixture.

### Failures hit and fixed
1. **A 500 on the first personalized feed.** The leave-one-out helper returns catalog
   indices, but the explanation looked them up as external item IDs. The smoke test caught
   it, and the error middleware turned it into a clean 500 rather than a traceback. A test
   now checks that `because_of` is a real liked ID whose title appears in the text.
2. **Port 8000 was already in use** on this Mac. The default moved to 8765, and
   `serve` honours `PORT`.
3. **The seed picks disappeared after the first like,** but the demo script needs three. They
   now stay until three likes, with a counter.
4. **Playwright 1.66 wanted a browser build that was not cached.** I pinned 1.64.0, whose
   Chromium 1248 was already in the cache, so nothing was downloaded.
5. **Poster initials sat under the movement badge.** Moved them.

### Limitations
- **The Docker image is 2.6 GB,** mostly PyTorch (D54).
- **One uvicorn worker:** throughput barely rises from concurrency 1 to 4 (GIL). Memory per
  worker is not measured.
- **Timeouts don't cancel work.** A timed-out request returns the popularity fallback, but
  the scoring thread keeps running until it finishes.
- **Playwright runs on the fixture only.** ml-1m serving is covered by `make demo DATA=ml-1m`
  and the benchmark.
- **Explanations on ml-1m can look odd.** For example, "Almost Famous: more like The Empire
  Strikes Back". They are honest leave-one-out results from a tower that leans popular
  (D39), not curated reasons.
- **Expired sessions** are only purged when a new session is created.
- **Not a git repository;** CI has not run.

### Next command
Milestone 5, release: freeze the champion (`ranker_no_cf` over the tower) and the baselines,
then run the locked test once, then the final report. These targets do not exist yet:

```bash
make freeze DATA=ml-1m
```

```bash
make final-test DATA=ml-1m CONFIRM=1
```

```bash
make report
```

---

## Checkpoint: Milestone 3 (Ranking) on MovieLens 1M (2026-12-13)

**Status:** Milestone 3 gate **passed**. `make ranker DATA=ml-1m` fit three rankers on
window B, and `make validate DATA=ml-1m` produced the window-C leaderboard with raw counts and
a reasoned recommendation. Window D is still unopened. Machine: Apple M4, CPU, xgboost 3.4.1
(Homebrew libomp 23.1.7), torch 2.15.0. Code revision for all M3 artifacts:
`src-1d41f21f42e11452`.

### Commands run, with real output

```text
$ uv lock && uv sync --locked     -> + xgboost 3.4.1 (macOS); Linux resolves xgboost-cpu
$ make ranker DATA=fixture && make validate DATA=fixture   (pipeline check only)
$ make ranker DATA=ml-1m          (11 s; 1,206 B decisions x 100 candidates = 120,600 rows)
  [ranker]           pool=tower           rounds=17 B-ES nDCG@10=0.2137 usable 1089/1206
  [ranker_no_cf]     pool=tower           rounds=41 B-ES nDCG@10=0.2201 usable 1089/1206
  [ranker_no_recent] pool=tower_long_only rounds=24 B-ES nDCG@10=0.2066 usable 1091/1206
  taste-shift threshold (B, q=0.75): 0.578182 (145/1206 B decisions defined)
  NumPy-vs-XGBoost parity, max |diff| over every usable row: 5.4e-8, 2.4e-7, 1.1e-7
$ make validate DATA=ml-1m        (13 s; 1174 decisions)
  system            Recall@100  nDCG@10  Hit@10  Cov@10
  popularity            0.3692   0.1025  0.4182  0.0341
  itemcf                0.3195   0.0734  0.3194  0.1787
  tower                 0.3967   0.0984  0.4353  0.2285
  tower_long_only       0.3988   0.0942  0.4344  0.1969
  pool_popularity       0.3967   0.1008  0.4174  0.0730
  pool_rrf              0.3967   0.0912  0.4114  0.1228
  ranker                0.3967   0.1075  0.4591  0.1807
  ranker_no_cf          0.3967   0.1052  0.4557  0.2148
  ranker_no_recent      0.3988   0.1090  0.4642  0.1172
  nDCG@10 ranker - tower:              +0.0092 [+0.0039, +0.0146]
  nDCG@10 ranker - pool_rrf:           +0.0164 [+0.0098, +0.0233]
  nDCG@10 ranker - popularity:         +0.0051 [-0.0017, +0.0117]
  nDCG@10 ranker_no_cf - popularity:   +0.0027 [-0.0040, +0.0094]
  nDCG@10 ranker_no_recent - popularity: +0.0065 [+0.0002, +0.0129]
  selection: ranker_no_cf (ranker_no_recent best; ranker_no_cf simplest within its CI)
$ make check                      -> ruff clean, 54 passed in 15.5 s
```

### Findings (validation only; details in docs/decisions.md D40-D45)
- The learned ranker beats every no-learning order of the same pool. It ties plain popularity
  overall, beats it for newer viewers (1-4 likes: +0.012, CI [+0.005, +0.020]) and ties for
  heavy viewers.
- The ablations (no item-CF features, no recent history) are flat. Recent-history pooling
  shows no benefit on the taste-shift slice (n = 110).
- The coded rule recommends `ranker_no_cf` for M4. It is also tied with popularity, so the
  locked test in M5 decides.

### Changes in this checkpoint
- New `ranking/` package: `features.py`, `ranker.py`, `xgb_fit.py`, `trees.py`.
- New `evaluation/run_validation.py`.
- New CLI commands and Make targets `ranker` and `validate`.
- New `[ranker]` and `[taste_shift]` config sections.
- `run_retrieval._select` accepts a candidate order.
- 8 new tests in `tests/test_ranking.py`.
- CI also runs `ranker` and `validate` on the fixture.
- Decisions D40-D45 added; P1, P3 and P4 updated.

### Failures hit and fixed
1. **The XGBoost sklearn wrapper needs scikit-learn.** I used the native `xgb.train` API
   instead of adding a dependency.
2. **`uv lock` pulled 300 MB CUDA NCCL wheels for Linux.** Linux now uses `xgboost-cpu`.
3. **OMP Error #15 aborted `make ranker`.** PyTorch and XGBoost each load an OpenMP runtime on
   macOS. The documented workaround is unsafe, so I isolated the XGBoost fit in a child
   process and added a NumPy tree scorer with a parity check on every fit (D43).
4. **A new test expected the wrong order.** Scoring by −rank keeps the order; the test was
   fixed, not the code.
5. **The selection rule first ignored the ablation rankers.** One of them scored best, so I
   widened the candidates to every executed system. This is post-hoc and is disclosed in
   D45. The narrow list had picked popularity.
6. **A missing `cfg` argument crashed `validate`** when the new caveat line was added. It was
   caught by the fixture run before ml-1m.

### Limitations
- XGBoost on macOS needs `brew install libomp`.
- The taste-shift slice is a genre-mix proxy. It is small (110 of 1,174) and undefined for
  viewers with fewer than 10 likes.
- No hyperparameter search: one fixed small configuration (D42), early-stopped on B.
- ms/decision for rerankers (about 1 ms) includes recomputing features; no serving benchmark
  yet.
- `make demo` still shows the M1 baselines; M4 wires the chosen pipeline into the product.
- Not a git repository; CI not run.

### Next command
Milestone 4, serving: a FastAPI service and a React UI that load the tower bundle and
`ranker_no_cf`, with feedback/undo, the "Tonight" control and a containerized demo. Its gate
in the spec is the following; `make e2e` and `make benchmark` do not exist yet:

```bash
make demo && make e2e && make benchmark
```

---

## Checkpoint: Milestone 2 (Personalization) on MovieLens 1M (2026-12-13)

**Status:** Milestone 2 gate **passed**. `make train DATA=ml-1m` produced four valid,
checksummed bundles, and `make retrieve-eval DATA=ml-1m` produced window-C results. The fixture
run was tested separately. Window D is still unopened. Machine: Apple M4, CPU only (4 torch
threads), torch 2.15.0, Python 3.12.13.

### Commands run, with real output

```text
$ uv lock && uv sync --locked      -> + torch==2.15.0 (Linux resolves to 2.15.0+cpu)
$ make train DATA=fixture          (11.5 s for four variants; fixture = pipeline check only)
$ make retrieve-eval DATA=fixture  -> reports/fixture/retrieval_C.md
$ make train DATA=ml-1m            (training rows: 193,325 from window A)
  [tower]           epochs=8 holdout R@100=0.5873 params=158944  99.2s bundle=6dfbaba19e77
  [tower_long_only] epochs=8 holdout R@100=0.4845 params=150752  95.8s bundle=a9905d421121
  [tower_no_logq]   epochs=8 holdout R@100=0.3949 params=158944 101.1s bundle=f1c587b0e045
  [tower_seed43]    epochs=7 holdout R@100=0.5872 params=158944 109.4s bundle=d0d1c7343325
$ make retrieve-eval DATA=ml-1m    (8.4 s; 1174 decisions; code src-9667760b4f9a833d)
  system           Recall@100  nDCG@10  Hit@10  Cov@10
  popularity           0.3692   0.1025  0.4182  0.0341
  content              0.0875   0.0232  0.1184  0.3194
  itemcf               0.3195   0.0734  0.3194  0.1787
  hybrid               0.3322   0.0738  0.3586  0.1206
  tower                0.3967   0.0984  0.4353  0.2285
  tower_long_only      0.3988   0.0942  0.4344  0.1969
  tower_no_logq        0.2004   0.0374  0.1831  0.5547
  tower_seed43         0.3989   0.0940  0.4302  0.2327
  fused                0.3873   0.0916  0.4174  0.1049
  Recall@100 tower - popularity: +0.0275 [+0.0104, +0.0450]
  Recall@100 tower - itemcf:     +0.0771 [+0.0589, +0.0968]
  nDCG@10 tower - popularity:    -0.0041 [-0.0128, +0.0041]
  nDCG@10 tower - itemcf:        +0.0250 [+0.0158, +0.0340]
  nDCG@10 tower - long_only:     +0.0041 [-0.0026, +0.0111]
  nDCG@10 tower - no_logq:       +0.0609 [+0.0527, +0.0691]
  nDCG@10 seed43 - seed42:       -0.0044 [-0.0105, +0.0017]
  selection rule: popularity (highest nDCG@10 on C)
$ make check                       -> ruff clean, 46 passed in 9.4 s
```

### Findings (validation only; details in docs/decisions.md D39)
- The two-tower model is the **best candidate generator** (highest Recall@100, with CIs
  excluding zero against popularity and item-CF). It becomes M3's retrieval stage.
- On feed order it **beats item-CF but ties popularity**, so the coded rule keeps popularity as
  the feed-order choice for now.
- logQ correction is essential (+0.061 nDCG@10). The recent-history pool's benefit is not
  measurable on C, and the second seed agrees within noise.
- Hard misses are concentrated in heavy viewers' less popular picks, where item-CF does slightly
  better. The two systems are complementary.

### Changes in this checkpoint
- New `retrieval/` package: `features.py`, `model.py`, `train.py`, `bundle.py`.
- New `evaluation/run_retrieval.py`.
- New CLI commands `train` and `retrieve-eval`, with Make targets.
- New `[tower]` config section and a `low_rating_max` label.
- `History` gained `negatives`, and `UserContext`/`user_context` were added. Recommenders accept
  an optional context.
- The evaluation runner now handles any set of methods. The baseline metrics are identical
  before and after this refactor (checked against the earlier ml-1m report).
- 9 new tests in `tests/test_retrieval.py`. CI now runs a fixture train + retrieve-eval smoke
  test.
- Decisions D30–D39 added; P2, P3 and P5 updated.

### Failures hit and fixed
1. The first draft's training loop encoded features with the model's float32 genre buffer,
   while serving used the catalog's float64 array. That would have broken bit-exact parity.
   Both now use the catalog array, and the parity test enforces it.
2. A PyTorch warning about converting a grad-tracking tensor to a float: now detached.
3. A mask test branch was conditional and could have passed without running. It is now an
   assertion.
4. Hard-miss bucket counts were in insertion order; they now follow the fixed bucket order.
5. Added a Recall@100 paired bootstrap after seeing that nDCG@10 alone could not separate
   retrieval quality from feed order, which the spec asks to measure separately.

### Limitations
- The bundles record code revision `src-1498360400dcc6bc` (training code). The reports were
  regenerated afterwards at `src-9667760b4f9a833d`; only evaluation and reporting code changed
  in between, and the bundles' checksums and catalog checks pass.
- Every variant hit the 8-epoch cap except seed 43 (7), so longer training is untested.
- Peak RSS (467 MB) is measured for the whole training process, not per variant.
- No serving latency benchmark yet: ms/decision is offline scoring time.
- The demo (`make demo`) still shows the baselines only; the tower reaches the product in M4.
- Not a git repository; CI not run.

### Next command
Milestone 3, ranking: build B-only decision groups over the tower's 100 candidates, fit an
XGBoost `rank:ndcg` ranker, and run the ablations and taste-shift slice on C:

```bash
make ranker DATA=ml-1m && make validate DATA=ml-1m
```

These targets do not exist yet; Milestone 3 implements them. The question it must answer is
whether reranking the tower's candidates beats popularity's feed order on the same 1,174
decisions.

---

## Checkpoint: Milestone 1 on MovieLens 1M (2026-12-13)

**Status:** Milestone 1 gate **passed** on ml-1m, validation window C only. Window D (locked
test) was not opened (`locked_test_opened: false` in the report). Same machine and environment as
below.

### Commands run, with real output

```text
$ make download-ml1m               (run on the owner's explicit request)
  local/raw/ml-1m.zip      5,917,549 bytes
  local/raw/ml-1m.zip.md5  "MD5 (ml-1m.zip) = c4d9eecfca2ab87c1945afe126590906"
$ make prepare DATA=ml-1m          (2.6 s)
  raw rating rows 1000209, retained 1000209, duplicates removed 0, rejected {}
  users 6040, rated items 3706, range 2000-04-25T23:05:32Z -> 2003-02-28T17:49:50Z
  archive sha256 a6898adb50b9ca05aa231689da44c217cb524e7ebd39d264c56e2832f2c54e20
  publisher md5 verified: true
  cutoffs T0 2000-11-20T02:39:25Z, T1 2000-11-26T06:42:19Z, T2 2000-12-17T20:01:10Z
  window A: 600124 events, 4082 users, 3575 items
  window B: 150027 events, 1233 users, 3465 items
  window C: 125029 events, 1223 users, 3373 items
  window D: 125029 events, 1367 users, 3444 items
  input events sha256 3ae2f3ccbbbdcd5df26dfd8c88793ad1538cc7dc1b5da8c080cee51c150a3645
$ make baselines DATA=ml-1m        (4.6 s wall; code src-e673e27898957058)
  window C: 1223 viewers, 1174 evaluable decisions, 711 cold
  method      Recall@100  nDCG@10  Hit@10  Cov@10
  popularity      0.3692   0.1025  0.4182  0.0341
  content         0.0875   0.0232  0.1184  0.3194
  itemcf          0.3195   0.0734  0.3194  0.1787
  hybrid          0.3322   0.0738  0.3586  0.1206
  nDCG@10 content - popularity: -0.0793 95% CI [-0.0887, -0.0707]
  nDCG@10 itemcf - popularity: -0.0291 95% CI [-0.0381, -0.0207]
  nDCG@10 hybrid - popularity: -0.0287 95% CI [-0.0364, -0.0210]
  nDCG@10 hybrid - itemcf: +0.0004 95% CI [-0.0057, +0.0064]
  slice 1-4  (n=710) itemcf - popularity: -0.0480 [-0.0604, -0.0353]
  slice 5-19 (n=57)  itemcf - popularity: -0.0217 [-0.0561, +0.0090]
  slice 20+  (n=407) itemcf - popularity: +0.0029 [-0.0090, +0.0132]
  cold start: 708 decisions, popularity nDCG@10 0.1372, all methods identical to popularity
$ make check                       -> ruff clean, 37 passed
```

### Finding
On this protocol, popularity is the strongest baseline. The advantage comes entirely from
viewers with 1–4 prior likes (60% of decisions, mostly mid-signup). For viewers with 20+ likes,
item-CF and popularity are tied. The protocol was not changed after seeing this (decisions
D29).

### Changes in this checkpoint
1. **Bug fixed before the first ml-1m run:** GroupLens ships a BSD-style `.md5`. The old parser
   read the first token (`MD5`) as the digest and would have failed a valid archive. Added
   `parse_md5_file` and `test_md5_file_formats` (D28).
2. Added a per-slice paired bootstrap (`slice_bootstrap`) to the report as a diagnostic. The
   fixture report was regenerated with the same code revision; its numbers are unchanged.

### Artifacts
- Public aggregate: `reports/ml-1m/baselines_C.{json,md}` and
  `reports/fixture/baselines_C.{json,md}`
- Local only (git-ignored, never redistribute): `local/raw/ml-1m.zip{,.md5}`,
  `local/ml-1m/prepared/*`, `local/ml-1m/runs/baselines_C/per_decision.jsonl`

### Limitations
- Window D is untouched, so no test-set claim exists.
- Hybrid weights are untuned (equal).
- The taste-shift slice and ablations are M3 work.
- No latency benchmark of a service yet: the ms/decision figures are offline scoring time only.
- Still not a git repository; CI still not run.

### Next command
Milestone 2, the two-tower retrieval model (adds PyTorch):

```bash
make train DATA=ml-1m && make retrieve-eval DATA=ml-1m
```

These targets do not exist yet; Milestone 2 implements them. The gate is to compare against
popularity **and** item-CF on the same 1,174 window-C decisions, with the 20+ slice reported
separately.

---

## Checkpoint: Milestones 0 and 1, fixture (2026-12-13; historical, superseded above)

**Machine:** Apple M4, 10 cores, 16 GB RAM, macOS (Darwin 25.5.0), arm64. Python 3.12.13
(uv-managed), uv 0.10.9, NumPy 2.5.5, SciPy 1.18.1. CPU only.
**MovieLens 1M archive:** not present on this machine, so every result below is **fixture
mode**. The ml-1m gate of Milestone 1 is **pending**.

### Done
- **M0 Foundation:**
  - Repo layout, `pyproject.toml` and `uv.lock`, `.gitignore` (keeps `local/` and archives out).
  - Configuration in `configs/default.toml`, seed 42 for every RNG.
  - Original fictional fixtures: `fixtures/demo` (generated), `fixtures/tiny` (hand-worked) and
    `fixtures/invalid`.
  - Test harness, a Makefile whose `help` lists only implemented targets, a fixture-only CI
    workflow, and an architecture note (`docs/architecture.md`).
  - `make demo`: a deterministic feed with no MovieLens needed.
- **M1 Evidence:**
  - MovieLens 1M adapter that reads the zip in memory: Latin-1 titles, `users.dat` skipped,
    unsafe paths and corrupt archives rejected, SHA-256 plus optional publisher MD5.
  - Validation and de-duplication, plus `data_profile.json`.
  - Chronological split with `split_manifest.json`.
  - One decision per viewer per window, plus a cold cohort.
  - Popularity, content, item-CF and RRF-hybrid baselines with traces.
  - Exact metrics, paired bootstrap, and a C-only baseline report.
  - Window D is locked in code.

### Commands run, with real output

```text
$ make setup                       -> Resolved 12 packages; .venv created from uv.lock
$ make check                       -> ruff: All checks passed! ; pytest: 36 passed in ~2s
$ make handcheck                   -> {"recall@3": 0.5, "hit@3": 1.0, "ndcg@3": 0.386853, "passed": true}
$ make prepare DATA=fixture
  raw rating rows 40974, retained 40969, duplicates removed 5, rejected {}
  users 1200, rated items 240, range 2000-01-02T08:11:51+00:00 -> 2002-12-28T14:29:56+00:00
  cutoffs T0 2001-06-10T01:30:25Z, T1 2001-11-11T05:24:04Z, T2 2002-04-23T19:31:00Z
  window A: 24581 events, 791 users, 239 items
  window B: 6145 events, 246 users, 239 items
  window C: 5120 events, 191 users, 239 items
  window D: 5123 events, 153 users, 240 items
  input events sha256 e234cf2ec65dcba1c54ee7e3cc0b36b2df3e218b780f2036eae389d21c76899e
$ make baselines DATA=fixture      (FIXTURE - NOT a research result)
  window C: 191 viewers, 184 evaluable decisions, 136 cold
  method      Recall@100  nDCG@10  Hit@10  Cov@10
  popularity      0.8340   0.1801  0.5707  0.1674
  content         0.8359   0.1371  0.4837  0.8661
  itemcf          0.9246   0.3009  0.7500  0.4435
  hybrid          0.9238   0.2782  0.7065  0.4059
  nDCG@10 content - popularity: -0.0430 95% CI [-0.0808, -0.0015]
  nDCG@10 itemcf - popularity: +0.1208 95% CI [+0.0866, +0.1561]
  nDCG@10 hybrid - popularity: +0.0981 95% CI [+0.0622, +0.1336]
  nDCG@10 hybrid - itemcf: -0.0227 95% CI [-0.0420, -0.0031]
$ make prepare DATA=ml-1m          -> exit 2: "MovieLens archive not found at .../local/raw/ml-1m.zip ...
                                      The ml-1m gate stays pending; fixture results are not a substitute."
$ make demo                        -> Nova / Juno / Blank feeds; Nova vs Juno share 0/10;
                                      exhausted catalog returns 3 titles
```

**Clean-copy check:** the repo was copied without `.venv` or `local/`, then `make setup`,
`make check`, `make prepare`, `make baselines` and `make demo` were run in the copy. Results: 35
tests passed (the MD5 test was added afterwards; 36 pass now); the leaderboard, bootstrap, decision log, input hash and code revision were
identical; the demo output was byte-identical.

**Scale smoke test (not MovieLens, not a result):** a synthetic archive in the ml-1m layout
(664,664 rows, 6,040 users, 3,700 movies, random ratings) ran through the ml-1m code path.
`prepare` took 1.4 s, and fit plus evaluation of 1,446 window-C decisions took 5.3 s. Item-CF
kept 357,700 of 9.33M similarity pairs, a 4.3 MB matrix. The run used the scratchpad, wrote
nothing to `reports/`, and its scores are meaningless.

### Artifacts
- Public aggregate: `reports/fixture/baselines_C.json`, `reports/fixture/baselines_C.md`
- Local only: `local/fixture/prepared/{events.npz, movies.json, split_manifest.json,
  data_profile.json, ingestion.json, rejected_rows.jsonl}`,
  `local/fixture/runs/baselines_C/per_decision.jsonl`
- Docs: `README.md`, `docs/decisions.md`, `docs/architecture.md`, `fixtures/README.md`

### Failures hit and fixed along the way
1. The first `uv sync` ran before `README.md` and `src/reelshift/` existed. The build then failed
   (missing README), and afterwards produced an editable install with no `.pth`, so imports
   failed. Fixed by adding the README and running `uv sync --reinstall-package reelshift`. A
   fresh `make setup` in a clean copy works.
2. ruff flagged one line over 100 characters and one f-string without placeholders. Both fixed.
3. Report slices sorted history buckets as text (`1-4, 20+, 5-19`). They now follow a fixed
   bucket order.
4. With 500 viewers, the first fixture left only 83 in window C. It was raised to 1,200 (D27).
5. The publisher-MD5 path had no test. Added `test_publisher_md5_is_verified_when_present`
   (a matching MD5 passes, a mismatch is fatal).
6. The decision builder recounted positives for every timestamp group. It now keeps an
   incremental count. The fixture results did not change.

### Limitations and unverified items
- **No MovieLens results exist.** The whole M1 ml-1m gate is pending until the archive is
  supplied.
- Taste-shift slice, ablations, two-tower model, ranker, latency benchmark, API and UI are not
  started.
- The project folder is not a git repository. Reports use a source-content hash as the code
  revision (D3).
- CI has been written but not run (nothing has been pushed).

### Unresolved decisions
- Hybrid source weights. Equal weights trail item-CF on the fixture; tune on ml-1m window C only
  (decisions P1).
- Whether to add the low-rating genre subtraction to the content baseline (a validation-only
  ablation, M3).

### Next command
With the archive available:

```bash
make download-ml1m && make prepare DATA=ml-1m && make baselines DATA=ml-1m
```

Then record the ml-1m window-C leaderboard here and start Milestone 2 (`make train DATA=ml-1m`).
