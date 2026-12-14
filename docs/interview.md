# Interview answers (evidence-backed)

Each answer points to a test or a report in this repository. Numbers are MovieLens 1M,
validation window C (1,174 viewers), unless stated otherwise. The locked test (window D,
1,326 viewers) was run once after the freeze; its numbers are marked "D".

### Why is this a recommendation system rather than search? What happens if we remove the viewer history?

- **There is no query.** The only input is what the viewer has liked or rated, and the
  output is a ranked list of unseen titles.
- **With no history, nothing is personal:** every method falls back to the popularity
  list, labelled as such. In window C, 711 of 1,223 viewers (58%) had no history at their
  first rating. They are scored separately from the 1,219 primary decisions, and every
  method's list for them was identical to popularity
  (`reports/ml-1m/baselines_C.json`, `cold_start.all_methods_identical_to_popularity`).
- **Tests:** `test_empty_history_falls_back_to_popularity`,
  `test_blank_viewer_gets_labelled_fallback`.

### Why can a better ranker fail when retrieval recall is low? Why can't reordering a fixed pool improve its recall?

- **The ranker only reorders the tower's 100 candidates.** If no future liked title is in
  those 100, every ordering of them scores zero.
- **That happened often:** for 19.8% of C decisions there was no target in the pool, the
  "candidate miss rate" (`reports/evaluation.md`).
- **Recall@100 can't move:** it counts targets in the *set*, so reordering the set cannot
  change it.
- **Enforced in code:** the evaluator asserts that tower, pool_rrf, pool_popularity and
  every ranker have identical per-decision Recall@100 (`check_recall_invariance` in
  `evaluation/run_validation.py`; `test_validate_end_to_end`). Both stages show 0.3967.

### What do time splits and same-second ratings change? Show one counterexample from a test.

- **A random split leaks the future.** Popularity, CF counts and embeddings would learn from
  ratings made after the moment being predicted.
- **This project splits globally by time** (A < T0 ≤ B < T1 ≤ C < T2 ≤ D):
  - every global statistic comes from A only;
  - each viewer gets one decision per window;
  - their history is strictly earlier than that decision.
- **Same-second ratings** (MovieLens users often rate dozens of films in one burst) are
  never split. A timestamp group goes wholly into one window, and the whole group at the
  decision time is held out together.
- **Counterexample 1** (`test_tied_timestamps_never_straddle_windows`): five ratings share
  timestamp 5. Cutting by row count alone would put some in one window and some in the
  next. The split keeps all five together.
- **Counterexample 2** (`test_later_events_cannot_change_earlier_decisions`): the test flips
  every later rating of a viewer and adds a new late rating. The earlier decision, its
  history, the popularity counts and every model's list and scores stay bit-identical.

### How does the system handle an unseen viewer, a brand-new item, and a visitor who changes their mind?

- **An unseen viewer** gets the popularity list, marked "Popularity fallback … not a
  personalized guess" until they like something (`test_blank_viewer_gets_labelled_fallback`).
- **A brand-new item** (no rating in window A) is outside the frozen catalog. It cannot be
  recommended until a retrain and a new release. This is a known blind spot
  ([model-card.md](model-card.md)).
- **A visitor who changes their mind** has several tools:
  - **Like** applies on the next request, with no retraining.
  - **Hide** excludes a title without penalising its genre.
  - **Undo** reverses the latest action and restores the exact order
    (`test_undo_latest_only_idempotent_and_restores_order`).
  - **Tonight** temporarily blends in a genre; emphasis 0 gives back the exact usual list
    (`test_tonight_zero_strength_is_exact_and_positive_strength_reranks`).
- **Inferred taste shift** was also measured: in the slice of viewers whose recent genre
  mix moved (110 viewers), adding recent history showed no measurable gain, −0.0085
  [−0.0374, +0.0182].

### Why might the simpler model beat the tower? Which metric and cohort influenced the final decision?

- **Popularity beat the tower on nDCG@10:** 0.1025 vs 0.0984, difference −0.0041
  [−0.0128, +0.0041].
- **Why:** the window-C viewers are mostly new signups rating well-known films in bulk, so
  "what everyone rates highly" is a strong predictor (D29, D39). The tower wins on
  candidate breadth instead: Recall@100 0.397 vs 0.369, and coverage 0.229 vs 0.034.
- **The decision metric was nDCG@10 on all 1,174 C decisions.** The rule is to take the best
  system, then prefer the simplest one whose difference from the best has a CI including
  zero.
  - **Best on C:** `ranker_no_recent` (0.1090).
  - **Chosen:** the simpler `ranker_no_cf` (0.1052), because the gap was +0.0038
    [−0.0017, +0.0091].
  - **Caveat, reported with the choice:** `ranker_no_cf` vs popularity is +0.0027
    [−0.0040, +0.0094]. It is not distinguishable from popularity on quality.
  - **The locked test confirmed it:** on D the difference is +0.0037 [−0.0028, +0.0103].
    The ranker's measurable gains held against the tower's own order (+0.0084
    [+0.0034, +0.0139]), and coverage was 0.266 vs 0.040.
- **The prior-likes slices** were reported as diagnostics only (`validation_C.md`); they did
  not drive the choice.

### What does the demo actually measure? What evidence would be needed to claim higher engagement?

- **The demo measures behaviour, not quality.** `make demo` and the Playwright tests check:
  - state changes, exclusions, undo and isolation;
  - fallback labels;
  - that explanations name real likes.
  Its feeds are fictional, and no number from it is evidence of quality.
- **Quality evidence** is offline and predictive: future 4–5 star ratings in a later time
  window.
- **Claiming engagement would need a randomized online experiment:**
  - viewers randomized between the popularity feed and the champion;
  - primary metric: save events per eligible feed session;
  - guardrails: hides, errors, fallback rate and latency;
  - a fixed horizon set in advance.
  The design is in `reports/evaluation.md`. It has not been run.
