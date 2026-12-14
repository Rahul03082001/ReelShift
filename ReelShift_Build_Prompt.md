# ReelShift | A personalized movie feed that listens

**Build prompt for Claude Code, Codex, or another coding agent**  
**Owner:** Rahul Gehlot · **Target:** Software Engineer, Machine Learning / Recommendation Systems  
**Main question:** Can we surface more movies that a person will rate highly than a popularity list or a strong collaborative filter, and can we respond to a change in taste without retraining?

## How to use this file

Save this file in the root of a new repository. If you have `ReelShift_Demo.html`, put a copy in `reference/` as a design reference. It is a working synthetic demo, not a required dependency, a source of training labels, or evidence of a PyTorch result. Do not delete it. The instructions below are complete without it.

**Paste this into your coding assistant:**

> Read ReelShift_Build_Prompt.md completely. Act as the implementing engineer. Inspect this repository and my environment, then implement Milestones 0 and 1 now. Run the tests. Leave me a working, reproducible baseline, not only a plan. Use the synthetic fixture if the MovieLens archive is absent. Record real outputs, limitations and the next command in PROGRESS.md. Never invent metrics, files, tests or users. Stop at that checkpoint unless I ask you to continue.

**Next session:**

> Read ReelShift_Build_Prompt.md, PROGRESS.md, and the latest actual test and metric artifacts. Verify the last checkpoint, implement the next unfinished milestone, run its acceptance tests, and update the record. Continue from the repository instead of rebuilding it. Do not open the final test set while choosing models.

If you prefer an uninterrupted build, explicitly ask the agent to complete all local milestones and stop before the locked test, nonlocal changes, or paid services. You can run the commands yourself. The first useful release is Milestone 2; the strongest résumé release is Milestone 5.

---

## 1. Product brief for the implementing engineer

Build **ReelShift**, a movie discovery product. A viewer has a long history of liking science fiction but wants something funny tonight. The app must answer three questions in under a minute:

1. Why are these ten movies here for this viewer instead of the ten most popular movies?
2. What changes after one new like, one hide, or a temporary genre choice? What stays the same?
3. What evidence shows that personalization helps on future ratings, and where does it underperform?

Treat this as a recommendation system, not a query-driven search engine. No search box is required to generate a feed. **The input is a viewer's prior interactions.** The output is an ordered list of unseen items with explanations and a controlled feedback loop. A new viewer with no preferences must also get sensible results.

Ship an actual product and a repeatable offline experiment. Use an uncomplicated monorepo. Implement small, reviewable changes, maintain tests, and leave a short explanation of each major technical decision. Do not depend on a paid API, an LLM, a GPU, proprietary posters, or a cloud account. Never push, publish, spend money, or modify external services without authorization.

### What makes the project worth building

- **Retrieval:** collaborative signals, content similarity, a learned PyTorch two-tower model, and a combined candidate set.
- **Ranking:** use a second model only if it beats or meaningfully complements a simpler ranker on validation. It is fine if item-to-item CF wins.
- **Feedback:** recent likes can adjust the feed immediately. A 'Tonight' genre preference is a temporary, reversible control, not a permanent change to a profile.
- **Quality:** measure retrieval separately from feed order. Compare against popularity **and** the best simple personalized baseline, on the same users and same catalog.
- **Engineering:** track model versions, write automated tests, bound latency, explain recommendations, capture failures, and demonstrate rollback.
- **Judgment:** distinguish predictive offline results, a synthetic demo, and genuinely observed user outcomes. Do not call a high movie rating a click, a viewing event, a conversion, or a purchase.

## 2. Scope, environment, and deliverables

Start CPU-first on an Apple Silicon Mac. Make the CPU path work on Linux CI. Detect available Python, Node, memory and disk. Prefer Python 3.11 or 3.12 with a compatible lockfile, PyTorch, NumPy, SciPy sparse matrices, pandas or Polars, scikit-learn and optional XGBoost. Use an exact matrix product for retrieval before trying FAISS. Use FastAPI, SQLite, React + TypeScript, Vite, pytest and Playwright. Keep training outside the HTTP process. Do not add Spark, Redis, Kafka, a vector database, or Kubernetes just to list them on the résumé.

Use Python virtual environments and a committed dependency lockfile. Prefer one package manager per language. Confirm package support locally before pinning. Enable MPS only when tested; document a CPU fallback and record device/version differences. Use a fixed default seed of 42. Save RNG seeds for Python, NumPy and torch. Document nondeterministic operations rather than claiming bit-for-bit reproducibility on all hardware.

Create a structure like this; adapt to existing conventions:

```text
README.md              PROGRESS.md           Makefile
configs/               pyproject.toml        web/
src/reelshift/
  data/                # adapters, validation, split manifests, snapshots
  baselines/           # popularity, content, item collaborative filtering
  retrieval/           # two towers, sampling, export and exact retrieval
  ranking/             # fusion, features, learned ranker, diversity
  evaluation/          # replay, relevance, slices, uncertainty, diagnostics
  serving/             # state, candidate service, explanations, events, API
tests/                 # small synthetic cases, API tests, train/serve parity
fixtures/              # original fictional items and interactions only
reports/               # aggregate metrics, plots, methods, model card
docs/                  # design, decisions, benchmark, API, demo, runbook
local/                 # ignored: data, records, checkpoints, indices, logs
```

In `PROGRESS.md` record completed work, exact executed commands, failures, artifacts, unresolved decisions and next command. Mark deferred work honestly. Provide a five-minute quickstart for the synthetic mode and a separate data-backed quickstart. Name important files in the report, avoid placeholder pages and remove dead controls.

## 3. Data contract and rights

Use **GroupLens MovieLens 1M** for the first real experiment. It contains 1,000,209 ratings from 6,040 users. These are source facts, not a claim the finished model trained on every rating. Use MovieLens 25M only as a later scale experiment. Never merge the releases or equate IDs across them.

| Mode | Source | Purpose |
| --- | --- | --- |
| fixture | Original fictional titles, owned/generated deterministic records | Offline installation, tests, shareable interactive demo |
| ml-1m | [Dataset page](https://grouplens.org/datasets/movielens/1m/) · [README and terms](https://files.grouplens.org/datasets/movielens/ml-1m-README.txt) | Default local research benchmark |
| ml-25m | [Dataset page](https://grouplens.org/datasets/movielens/25m/) · [README and terms](https://files.grouplens.org/datasets/movielens/ml-25m-README.html) | Optional scaling study only |

Read the GroupLens terms and cite Harper and Konstan, [The MovieLens Datasets: History and Context](https://doi.org/10.1145/2827872). The public repository should include source code, reproducible commands, original fixtures and aggregate results. Do not redistribute MovieLens data. Keep source files, user histories, title dumps, derived row-level records, trained artifacts and indices local by default. Use fictional titles and data for the public demo. Respect research-use conditions and obtain any required permission before commercial use. Do not imply endorsement.

### Ingestion

1. Accept `--archive PATH`. Also give a command for downloading the official zip when the user explicitly requests it. If unavailable, use fixture mode with a visible label. Never silently substitute fixture metrics for real results.
2. Check the publisher's matching checksum when available, compute a SHA-256 for reproducibility, record source, timestamp, bytes, parser and dataset ID. Reject corrupt archives, missing required files, or unsafe extraction paths. Do not execute downloaded scripts.
3. For 1M parse `ratings.dat` as `userId::movieId::rating::timestamp`, `movies.dat` as `movieId::title::genres` with pipe-separated genres, no headers. Decode legacy title text explicitly, e.g. Latin-1; retain the original ID and use a separate contiguous embedding map. Skip `users.dat` entirely. For 25M parse quoted UTF-8 CSV with genuine CSV readers. Keep UTC epoch seconds. Sort by time, never file order.
4. Validate ID joins, rating range and steps, missing or malformed rows, duplicate (user,item) events, conflicting ratings at one timestamp, tied timestamps, and outliers. De-duplicate exact rows deterministically; log or reject conflicts, never silently cherry-pick. At a cutoff use only the latest known prior rating per pair. Do not deduplicate using the eventual final rating.
5. Produce `data_profile.json` with raw/retained counts, rejected reasons, unique users/items, date range, distribution of interactions per user, timestamp ties, genre coverage and sparsity. Do not infer missing IDs are lost data. Ignore demographics, tags and genome scores. Metadata is limited to static genres; the year is for display only.

**Fixture requirement:** include behavior clusters, overlapping tastes, multi-genre items, zero-history users, a user with no positive labels, duplicate events, a time tie, and a movie first appearing after the cutoff. Provide clean fixtures and separate invalid-input fixtures. Use a tiny hand-worked example for exact tests and a larger generated fixture for a convincing demo. Do not report fixture performance as a research result.

## 4. Prediction task and a leakage-resistant split

**Prediction:** Given ratings strictly before decision time, rank unseen movies so that the movies a viewer will rate 4 or 5 appear near the top. We are predicting future *recorded ratings*, not proving a person actually watched or enjoyed a recommendation. A low rating is explicit feedback; an unrated movie is unobserved, not a known dislike. MovieLens contains no reliable impressions or live 'Tonight' labels.

### Frozen experiment design

Use **global chronological boundaries**. Assign an entire timestamp to the same window. For the default split, use approximate cumulative event fractions 60%, 75%, 87.5% and 100%. Resolve each inner cutoff to the timestamp at that quantile; record the actual timestamps, actual counts and input hash in `split_manifest.json`. Reject empty or overlapping intervals. Keep this manifest fixed for every method.

| Interval | Purpose | Allowed work |
| --- | --- | --- |
| A: before T0 | Base training | Learn collaborative counts, popularity, item map, features, retrieval weights, index |
| B: [T0, T1) | Ranker fit | Use frozen A retrieval on B prefixes. Fit ranker on B labels only |
| C: [T1, T2) | Validation | Pick retrieval strategy, ranker, blending weights, thresholds, ablations and promotion decision |
| D: T2 onward | Locked test | Evaluate the frozen chosen pipeline and predeclared comparators once. No tuning |

Keep an internal early-stop split at the end of A for the tower; choose epochs there and then refit on A. Use a B-internal chronological split for ranker stopping, keeping each decision group intact. All learned global statistics including vocabularies and popularity use A only. Freeze the catalog to movies with at least one observed A rating. Do not retrain on C labels for the main result. A later production refit must have a different artifact ID and cannot inherit the benchmark.

### Exactly one primary evaluation example per user per window

For B, C and D independently:

1. Walk each viewer's timestamp groups chronologically. Use the first timestamp in that window with **at least three distinct prior rated items and at least one prior positive in the frozen catalog**. Do not look at the current or future ratings to choose the timestamp. Histories may contain earlier observed events from previous windows or the current window. No model or global feature is updated. All tied events at the decision timestamp are held out together.
2. Define `seen` as every previously rated item, even low ratings. Feed only the strictly earlier history to the method. Eligible items are the frozen catalog minus seen items. Use the most recent 50 positive items for model features if needed, but the exclusion set must include the entire history. For a tied history group use a deterministic order to truncate, not to predict another event in the tie.
3. Targets are distinct eligible items rated at least 4 in the next five timestamp groups, starting at the decision timestamp and never crossing the end of the window. Report the number of groups actually available; run a sensitivity check on full horizons if feasible. For repeated outcomes use the first observed rating of that item in the horizon. Exclude seen items and count positives outside the catalog separately. Do not advance to a better target if the chosen horizon has no hits.
4. Log all window users, users with enough history, decisions with zero eligible targets, excluded positives, and metric denominators. Compute positive-conditioned ranking metrics on a fixed set of decisions with at least one eligible positive. Every retrieval miss on these decisions counts as **zero**. Report fraction evaluable and fraction with no history. Do not let each method choose its own evaluable population.
5. Evaluate cold start separately on the first timestamp of users with no history. Evaluate sparse users in a separate cohort or as a clearly defined slice. Do not combine multiple overlapping examples into a headline score. Log counts if a slice is too small. Ties and bulk historical ratings can make this task noisy; explain why it is not a clean measure of watch order.

**Leakage checks:** assert `max(history_time) < decision_time`, no timestamp groups straddle splits, no seen item in the slate, and no records from D in any fit or tuning input. Demonstrate that adding a later event with cutoffs held fixed cannot change an earlier candidate list, feature vector or score. Do not compute popularity, item means, genre priors or mappings on the whole file. Ban future-derived features such as eventual user activity or final item popularity. Do not choose between strategies after reading the locked score.

## 5. Implement the recommendation pipeline

### 5.1 Baselines that can win

First produce a recommendation for a single fictional person with a trace showing scores and exclusions. Then batch the same functions for offline evaluation.

- **Popularity:** descending count of distinct A viewers with a rating of at least 4, then item ID ascending. Filter seen items before top K. No global averages from the future.
- **Content:** binary multi-genre item vectors with L2 normalization. A viewer vector is the normalized mean of liked item vectors. Compare by cosine similarity. Treat an unknown genre vector as zero, never NaN. Optionally subtract low-rated preferences as a validation-only ablation.
- **Item-to-item collaborative filtering (CF):** binary sparse user-item likes `X` from A. For each pair compute co-like counts `c(i,j)` and shrunk cosine `c(i,j) / sqrt(c(i,i)*c(j,j)) * c(i,j)/(c(i,j)+10)`. Zero the diagonal, handle zero support, and keep the 100 highest positive neighbors per item. Score a candidate by its mean similarity to previously liked items. Use sparse or blocked multiplication on larger catalogs. Record truncation and memory.
- **Simple hybrid:** combine CF, genre and popularity rankings using reciprocal rank fusion. Use this as a strong, explainable competitor. Empty histories fall back to popularity. Resolve ties deterministically and backfill before truncating. Preserve the origin and original rank of each candidate.

Record a baseline leaderboard **before** training a neural model. Show two disjoint histories producing distinct feeds, a cold profile and an exhausted catalog. A popular title may legitimately appear in several feeds.

### 5.2 PyTorch two-tower retrieval

Implement a genuine jointly trained retrieval model; do not describe a pretrained text encoder, an API call or a weighted sum as a trained two-tower model.

- **User tower:** encode previous positive movie IDs and genre vectors. Pool a long-term history and a short recent history (last five positives) with masks. Concatenate both with count and optional low-rating genre features. Project through a small MLP and normalize to a 64-dimensional vector. Avoid relying on a learned user ID; a visitor who selects a few movies must be scoreable. Implement a version without recent history for the ablation.
- **Item tower:** 32-dimensional learned movie ID embedding plus a projected multi-hot genre vector, then an MLP and normalization to 64 dimensions. Reserve explicit padding and unknown indices. Document whether the item embeddings used by the user encoder are tied to this tower. Pad values must not influence representations.
- **Training rows:** within A, build each positive target from a strictly earlier user prefix. Do not put the target ID, same-second interactions or future user ratings in its features. Sample distinct time groups efficiently without constructing all prefixes as separate large arrays. Log skipped rows. Build training time features only from information available before that training target.
- **Objective:** cosine logits divided by temperature. Start with an in-batch sampled-softmax loss with the diagonal as positive. Batch examples by time or mask negatives that were not yet available at each row's timestamp. Mask accidental duplicates, same-time co-positives and previously known positives among negatives, retaining the diagonal. Handle all-masked rows explicitly or draw additional eligible unknowns from the prior catalog. Do not mask using future labels. Explain popularity bias in in-batch sampling. A simpler correct fallback is uniform time-eligible sampled negatives with a documented sampling policy.
- **Initial settings:** CPU, seed 42, AdamW, 64-dimensional output, batch 256 or smaller, LR 0.001, temperature 0.1, up to eight epochs with early stopping. These are starting values, not performance claims. Overfit a tiny fixture first and test decreasing loss and finite gradients.
- **Serving:** export a contiguous normalized item matrix, ordered external IDs and model configuration together. Score with batched dot products. Mask seen IDs **before** selection. Never construct a dense all-users-by-all-movies matrix for the full experiment. Compare exact NumPy or torch results with a tiny brute-force reference. Add FAISS only with an actual performance justification. Measure ANN agreement against exact neighbors separately from recommendation quality.
- **Evaluation:** record training curves, chosen checkpoint, parameter count, runtime, peak memory, index size, candidate Recall@100, and downstream nDCG@10. Compare against item CF with the same candidate budget. Fallback to the best simple system if the tower does not improve the trade-off.

### 5.3 Candidate fusion and second-stage ranking

Use a fixed budget of **100 unique eligible candidates** per method, or all eligible items if fewer. For a hybrid, take top 100 per source from the tower, CF, content and popularity, deduplicate, score via `sum(source_weight / (60 + source_rank))` using 1-based ranks, then truncate to **100 total**. Start with equal weights. Log the union size and contribution of each source. No hidden advantage from a larger final pool. Use deterministic tie-breaking and never inject target items into the candidates.

1. Establish a no-learned-ranker reference: sort candidates by fusion score. Evaluate the original source rankings too.
2. On B, collect features from the frozen A retrievers using the exact serving path: retrieval scores and ranks, source presence flags, CF support, genre affinity, log popularity, history length, recent affinity and like/dislike genre overlap. Fit any ranker-specific transformers on B only. Missing source scores must use explicit defaults and flags.
3. Train a small XGBoost learning-to-rank model with `rank:ndcg`, grouped by decision ID. Keep each query group together and sorted consistently; never leak raw user IDs or future item statistics. Use future eligible high ratings as positives. Unobserved candidates are unjudged proxy negatives. Report groups with all-identical labels; omit them from pairwise fitting only, never from end-to-end evaluation. If examples are inadequate, keep fusion and document the limitation.
4. Evaluate on the **same candidate set** before and after reranking. Reranking the same 100 cannot improve Recall@100. If it changes, diagnose the evaluator. Compute final nDCG against the whole eligible target set, not just retrieved positives. Keep a candidate-miss versus ranking-miss breakdown.
5. Optional final pass: compare diversity-aware reranking with the unmodified top ten. For example, greedily penalize maximum genre cosine to items already chosen after putting relevance on a bounded rank scale. Tune only on C; report relevance, coverage and diversity together.

## 6. The differentiator: a reversible change of taste

This is the feature to show in interviews. Build three views: **Popular**, **For you**, **Tonight**. Both personalized modes must be based on the same viewer. Popular should exclude their seen and hidden items too, so this is an apples-to-apples comparison.

- **For you:** use the chosen pipeline and durable likes or ratings. Show up to ten unseen titles, e.g. 'More like Solar Ferry' only when that title actually contributed. Prefer honest source descriptions over invented causal explanations. For nonlinear rankers distinguish retrieval provenance from model attribution.
- **Tonight:** let the viewer request a genre and optionally adjust emphasis. Add candidates from a genre-specific list before final truncation so a genre missing from the usual top candidates has a chance. A simple first pass is `(1 - a) * normalized_rank_score + a * genre_match`, where `a` is visible, validated and bounded. Rerank the candidate set; do not touch training data. With `a=0` or no genre, return the exact original list with identical IDs and order. This is an explicit control, not a claim of inferred mood.
- **Like:** append one positive to this demo profile, exclude it, and rescore in the next request without retraining embeddings. **Hide:** exclude that title, without treating it as an explicit negative for the whole genre. **Undo:** reverse the latest user action; demonstrate restoration of ordering for an unchanged model. **Clear tonight:** remove only temporary intent. **Reset demo:** restore the chosen fictional profile.
- **Compare:** show movement in rank, new entries, overlap@10, or similarity to the current favorite. Explain time-to-first-result and how many candidates each source provided. Report 'new to top 10' rather than making up a rank for an item outside the list.
- **Research question:** does recent history improve recommendations when preferences appear to change? Compare long-only and long-plus-recent history on identical C decisions. Define a taste-shift slice using only earlier ratings: at least ten positives, compare normalized genre frequencies of last five vs older positives using total variation distance. Set the threshold on B, e.g. B's 75th percentile, and freeze it. Do not include tied events on both sides of a time cut without documenting the rule. This behavioral proxy is separate from the explicit control. Do not use a held-out liked movie's genre as an input. If the slice is tiny, report counts and avoid a general claim.

## 7. Evaluation and decision rules

Produce a table with every executed system: popularity, content, item CF, simple hybrid, tower alone, fused retrieval, fused + ranker, and any diversity variant. Distinguish validation and locked test tables. Leave unrun variants out, not as zeros.

| Measure | Exact contract |
| --- | --- |
| Retrieval Recall@100 | Unique relevant titles in the candidate pool divided by all eligible target titles for that decision. |
| nDCG@10, primary | Binary gain 1 for a target, 0 otherwise. Sum gain divided by log2(rank+1) at ranks 1–10. Divide by the ideal sum for min(10, number of eligible targets). Macro-average over the same positive-bearing decisions. |
| HitRate@10 | Fraction of those decisions with one or more targets in the final ten. |
| Coverage@10 | Number of distinct titles in all reported top tens divided by the size of the frozen catalog, reported by cohort. |
| Diversity@10 | Average pairwise 1 minus genre cosine within each slate. Report undefined cases separately, including slates with fewer than two valid genre vectors. |
| Long-tail exposure | Fraction of recommended slots outside the most popular 20% of catalog items by A positive count; document tie handling. |
| Service latency | Warm p50, p95 and p99, throughput, errors and fallback rate by profile and concurrency. Show cold start separately. |

**Hand check:** target set {A, B}, predictions [C, A, D, B]. At K=3 recall = 1/2, hit = 1, and nDCG = `(1/log2(3)) / (1 + 1/log2(3))`, about 0.38685. If the system misses every target, nDCG and recall are zero. Assert duplicates are a pipeline error, not extra credit.

### Reporting rules

- Use the same decision IDs for paired model comparisons. Report unique users, catalog size, decision counts, target prevalence, filtering exclusions, missing-catalog positive rate, and histories by length. Include 0-history, 1–4, 5–19 and 20+ prior positives as applicable. Separate cold evaluation if the protocol differs.
- Estimate paired 95% bootstrap intervals by resampling users, e.g. 1,000 seeded resamples, for the main difference in nDCG@10. Report raw metrics, absolute difference and relative lift only when the baseline is nonzero. Include a second seed check for the learned models if compute permits.
- Run at least these ablations: no collaborative source; no recent history; no learned reranker. Hold the candidate budget and evaluation users fixed. Investigate one win and one loss with anonymized aggregate diagnostics, not exposed rating histories.
- Define the candidate to ship using C only. Favor simplicity when the measured benefit is negligible or uncertain. Initial engineering target: warm end-to-end p95 under 150 ms for ten recommendations at concurrency 4, including exclusions, feature generation and response serialization. This is a **target**, never an achieved result by default. Document trade-offs even if the goal is missed.
- Lock config, data hash, code revision, model versions, cohort, baseline and planned comparisons in a manifest before running D. A test command should require an explicit flag and refuse accidental reruns. Archive per-model records locally. Publish aggregate metrics only. Document any invalid experiment or forced rerun separately.
- Do not invent a business metric. The offline proxy is 'how often at least one future highly rated title appears in the first ten.' Design a future user-randomized experiment around **save events per eligible feed session**, with hides, failures and latency as guardrails. State the denominator, attribution window, randomization unit, missing-data handling and stopping rule. Never label a simulated or offline comparison as an A/B test.

## 8. Build the product around the model

### Serving contract

Use one FastAPI service with typed requests and responses. Expose only fictional or explicitly created demo sessions. Never let a visitor select an arbitrary MovieLens user. If no interaction data is available serve an explained popularity fallback rather than a fabricated personalized prediction.

| Endpoint | Behavior |
| --- | --- |
| `POST /v1/sessions` | Create an isolated, opaque demo session from a synthetic profile or a blank start. Only seed original demo data. |
| `GET /v1/feed?mode=for_you&k=10` | Return unseen items, ranks, safe explanations, model version, state version, trace ID and fallback status. Optional temporary genre and strength only for Tonight. |
| `POST /v1/feedback` | Accept an item ID, like/hide, event UUID, request ID and expected state version. Apply once, update state atomically and invalidate stale results. |
| `POST /v1/undo` | Undo a specific most recent applied event idempotently. No cross-session actions. |
| `DELETE /v1/sessions/current` | Remove demo feedback for just this anonymous session. |
| `GET /health/live` and `GET /health/ready` | Report process and artifact readiness separately, including explicit degraded mode. |

Use an HTTP-only session cookie for same-origin demo sessions, same-site protection and validation for writes. Validate k in 1–50, known genres, finite strength in [0,1], model-compatible IDs and state versions. Return understandable 4xx errors for invalid input, stale state or conflicting duplicate IDs. A retried event with the same ID and body must not increment preference twice. Use a unique constraint and a transaction. Drop stale browser responses. Keep a small session expiry. Avoid exposing raw per-user logs, tokens or arbitrary artifact filenames.

The service should load one consistent versioned bundle: weights, vocabulary, ordered IDs, item matrix, preprocessing code version, normalizers, class names, feature schema and checksums. Reject mismatched components. Preserve the previous known good bundle. Demonstrate one intentional bad update in a local test and a recovery. Use the same feature code in training and serving. Provide runbooks for stale artifacts, empty feeds and slow requests. No raw user identifiers in monitoring labels.

### Interface and demo script

Create a responsive, keyboard-accessible React interface with clear hierarchy, a switchable fictional profile, seed picks for onboarding, a ranked grid, simple original artwork, a compact explanation panel, loading/empty/error states, and actions that work at mobile widths. Do not depend on third-party image URLs. For a fair comparison, popularity must be recomputed on the same exclusions. Label the active backend, dataset and whether a fallback happened.

Record this **60–90 second demo** once implemented:

1. Start as a blank viewer; show the popularity fallback.
2. Like three movies; show a personalized slate versus popularity with the same seen items removed.
3. Switch from the usual science-fiction profile to comedy for tonight. Show a film entering the top ten and the signal responsible.
4. Hide a movie, refresh, undo the hide, and clear tonight's genre. Verify the original order returns for a fixed model.
5. Switch to a different viewer. Show session isolation and distinct recommendations.
6. Open the evaluation report. Explain one measured improvement or loss against item CF and the measured latency on named hardware. Never mix demo metrics with MovieLens results.

### Reliability and measurement

Add structured timings for retrieval, feature computation, ranking and serialization. Track aggregate errors, fallback rate, empty/short slates and repeat recommendations. Keep logs minimal and local by default. Run a reproducible load test with a fixed mix of cold and warm profiles, 50 warm-up requests, then at least 500 measured requests at concurrency 1 and 4 separately if hardware permits. Log request count, p50/p95/p99, throughput, failures, machine, thread count, dataset, model version, warmup and whether HTTP/network overhead is included. Include warnings for undersized runs. Never equate the number of offline ratings with concurrent users or production traffic.

## 9. Testing contract

Use tests that catch real failures. Run small deterministic fixtures in pull-request CI without external data access. Keep real-data evaluation opt-in and excluded from public CI artifacts.

| Area | Evidence required |
| --- | --- |
| Data | Encoding, noncontiguous IDs, repeated pair, invalid input, UTC ties, omitted demographics, unseen future item |
| Leakage | Changing a later rating cannot change an earlier profile, feature or prediction; no same-time target in history; training sees no test records |
| Retrieval | Top-k agrees with brute force; empty queues and ties deterministic; all seen/hidden IDs excluded; full-list backfill or honest short result |
| Learning | Padding invariance; finite gradients; duplicate positive masking; tiny overfit case; model export/load parity |
| Ranking | Correct query boundaries, no injected positives, shared features, same-candidate Recall@100 invariant, metric example above |
| Feedback | Duplicate/reordered events, reset, undo, conflicting versions, user isolation, setting genre strength to zero restores exact original list |
| Robustness | Missing index, mismatched mapping, timeout fallback, rollback, no NaN scores, stable explanations |
| UI | Playwright: blank start, three likes, compare, temporary intent, hide, undo, clear, profile change, mobile layout, keyboard controls |
| Release | CPU-only quickstart from a clean checkout, no secrets, data files or personal records tracked, all links and documented commands verified |

Include a CI workflow for lint, unit and API tests, a small model smoke test, frontend checks and one end-to-end demo. Use an explicit offline or fixture flag so a passing CI result cannot be mistaken for successful MovieLens training.

## 10. Milestones and acceptance gates

Treat the following commands as a **target interface to implement**. They do not already exist in the HTML prototype. Every target must run real code and exit nonzero on failure. A help target should print exactly what is implemented. Use the Python module equivalents if Make is unavailable. Do not silently download dependencies or data during a test.

| Milestone | Work | Exit gate |
| --- | --- | --- |
| 0 · Foundation | Create environment, repo layout, ignores, seed, original demo fixtures, test harness and architecture note. | `make setup`, `make test` and `make demo` run. A new user can get a deterministic list even without MovieLens. |
| 1 · Evidence | Implement the 1M adapter, validation, manifest, time-aware examples, popularity, genre and item CF baselines, exact metrics and traces. | `make prepare DATA=fixture`, `make baselines DATA=fixture`, hand-check metrics, then repeat locally with `DATA=ml-1m` if provided. Write a C-only baseline report. |
| 2 · Personalization | Train two towers, export an exact index, implement hybrid retrieval, compare user representations, inspect hard misses. | `make train DATA=ml-1m` and `make retrieve-eval DATA=ml-1m` produce valid checkpoints and C results, or a clear missing-data error. Test a fixture run separately. |
| 3 · Ranking | Build B-only groups, fit the reranker, run ablations, confidence intervals and taste-shift analysis on C. | `make ranker DATA=ml-1m` and `make validate DATA=ml-1m` produce a leaderboard with raw counts and a reasoned recommendation. |
| 4 · Serving | Deliver API, feedback, frontend, traceable explanations, versioned artifacts, fallback and containerized local demo. | `make demo`, `make e2e`, `make benchmark` run; scripts verify state changes and model integrity. |
| 5 · Release | Freeze the champion and baselines; run final D only when explicitly requested. Publish reproducible docs and a demo script. | `make freeze DATA=ml-1m`, then `make final-test DATA=ml-1m CONFIRM=1` once, then `make report`. Verify from a clean copy. |

If time is short, complete Milestones 0–2 and a thin UI. Prioritize a trustworthy baseline over adding features. Missing data means the relevant gate is **pending**, even if synthetic tests pass.

### Optional scale phase, only after the main study

Use MovieLens 25M in a separate run directory with a new split manifest and a new model. Use batched ingest, Parquet caches, array-backed histories and blockwise sparse multiplication. Compare runtime, memory and throughput at declared sizes. If a user sample is needed, take a fixed deterministic hash sample of users with their entire histories and label it a sample. Never say 'trained on 25M' if you only downloaded the archive or trained on a subset. If exact retrieval is too slow, implement an approximate index and compare its speed, memory and nearest-neighbor recall. Distributed preprocessing with PySpark is a later experiment only if a measured bottleneck warrants it.

## 11. Final deliverables and interview proof

1. `README.md` with one product screenshot, demo link if actually live, quickstart, two-stage architecture diagram, reproduction steps and a concise measured comparison.
2. `reports/metrics.json` and `reports/evaluation.md` with dataset hash, cutoffs, A/B/C/D counts, candidate budget, cohort sizes, uncertainty, quality, latency, exact hardware, seeds and failure analysis. Produce a validation-only report until D is authorized.
3. `docs/model-card.md` with intended use, known blind spots, selection bias, cold users and new items, and which parts are fixed or learned. Add `docs/decisions.md` comparing exact vs approximate search, long vs recent history and the final model vs the strongest baseline.
4. `docs/operations.md` with benchmark command, metrics, safe artifact promotion, fallback and rollback. `docs/demo.md` with the short demo above. `docs/interview.md` with evidence-backed answers to the questions below.
5. `docs/resume-evidence.md` with a table mapping each proposed claim to a command and artifact. Write an unmeasured claim as a pending experiment, not a résumé bullet. Include dates only when documented.

**Questions the owner should be able to answer without AI:**

- Why is this a recommendation system rather than search? What happens if we remove the viewer history?
- Why can a better ranker fail when retrieval recall is low? Why can't reordering a fixed pool improve its recall?
- What do time splits and same-second ratings change? Show one counterexample from a test.
- How does the system handle an unseen viewer, a brand-new item, and a visitor who changes their mind?
- Why might the simpler model beat the tower? Which metric and cohort influenced the final decision?
- What does the demo actually measure? What evidence would be needed to claim higher engagement?

### Résumé templates — fill only after evidence exists

- Built a personalized movie feed using [actual candidate models] and [chosen ranker], evaluated on [N] eligible users and [M] catalog items from [dataset].
- Improved nDCG@10 from [baseline] to [result] against [strongest named baseline] on a locked chronological test; measured Recall@100 of [value] under a fixed candidate budget.
- Served [K] recommendations through FastAPI at [p95] ms p95 over [requests] requests at [concurrency] on [hardware], supporting immediate feedback, exclusions and undo.

If the ranking improvement is not positive, replace the second bullet with an actual finding or a measured trade-off. If the service only ran locally, call it a local benchmark. Never present scripted feedback as real users, offline metrics as business lift, or a portfolio project as a year of professional experience.

## 12. Technical reading

Use these sources for context; the design choices above are project requirements, not promises of expected performance.

- [GroupLens: MovieLens 1M details and terms](https://files.grouplens.org/datasets/movielens/ml-1m-README.txt) and [25M details and terms](https://files.grouplens.org/datasets/movielens/ml-25m-README.html).
- [Covington, Adams and Sargin: Deep Neural Networks for YouTube Recommendations](https://research.google/pubs/deep-neural-networks-for-youtube-recommendations/) — candidate generation and ranking.
- [Sampling-Bias-Corrected Neural Modeling for Large Corpus Item Recommendations](https://research.google/pubs/sampling-bias-corrected-neural-modeling-for-large-corpus-item-recommendations/) — two-tower learning and sampling bias.
- [Ji et al.: A Critical Study on Data Leakage in Recommender System Offline Evaluation](https://arxiv.org/abs/2010.11060) — chronological evaluation.

**Now implement the requested milestone.** Report what you ran, what passed, the exact artifact paths, what is still unverified, and one next command. Do not end with a plan when you can produce working code.

