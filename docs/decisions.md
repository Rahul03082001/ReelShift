# ReelShift decision record

Each entry gives the decision, the reason for it, and what it costs. Entries are grouped by
area and numbered so code comments, reviews and later milestones can refer to them (for
example, "see D10"). When a later milestone reverses a decision, add a new entry that
supersedes the old one. Do not edit history.

Status legend: **Active** (in force), **Pending** (needs evidence from a later milestone),
**Superseded**.

---

## Scope and tooling

### D1. Build Milestones 0 and 1 first, then stop at the checkpoint. *(Active)*
- **Decision:** Implement the foundation (environment, layout, fixtures, tests, demo) and the
  evidence layer (MovieLens 1M adapter, validation, split manifest, time-aware examples,
  popularity/content/item-CF/hybrid baselines, exact metrics, window-C report). The two-tower
  model, ranker, API and web UI are not started.
- **Why:** The build prompt's default instruction is to deliver a working, reproducible baseline
  before any neural model, and to stop at that checkpoint. A neural model is only worth
  building if it can be compared against a trustworthy baseline on a frozen protocol.
- **Cost:** No interactive product yet. `make demo` is a command-line trace for now.

### D2. Python 3.12, `uv`, a committed `uv.lock`, and only NumPy + SciPy at runtime. *(Active)*
- **Decision:** Pin `requires-python = ">=3.11,<3.13"` and run on the uv-managed 3.12. The
  runtime dependencies are `numpy` and `scipy`; the dev dependencies are `pytest` and `ruff`.
  pandas, PyTorch, FastAPI and XGBoost are deliberately absent.
- **Why:** One package manager per language. MovieLens 1M (1M rows) parses in seconds with
  plain Python and NumPy, so pandas would add weight without benefit. Each later dependency is
  added in the milestone that first needs it: PyTorch in M2, XGBoost in M3, FastAPI in M4.
- **Cost:** The parser is hand-written. Tests cover encoding, malformed rows and archive
  safety.

### D3. The code revision is a content hash of the source tree, not a git SHA. *(Active)*
- **Decision:** `code_revision()` hashes `src/reelshift/**/*.py` and `configs/default.toml`.
- **Why:** The project folder is not a git repository yet, and the hash still works if it never
  becomes one. It changes exactly when the code or config that produced a report changes.
- **Cost:** It cannot be looked up in git history. Once the repo is under git, record the commit
  as well.

### D4. Every command is a real Make target that exits non-zero on failure; `make help` lists only implemented targets. *(Active)*
- **Why:** The prompt treats the command interface as a contract. Advertising `make train`
  before it exists would be a dead control.

---

## Data ingestion and validation

### D5. Read the MovieLens archive in memory and never extract it. *(Active)*
- **Decision:** `read_ml1m_archive` opens the zip and rejects absolute, `..` or backslash member
  paths. It runs a CRC check (`testzip`), requires exactly one `ratings.dat` and one
  `movies.dat`, caps member size, and decodes `movies.dat` explicitly as Latin-1. `users.dat` is
  never read.
- **Why:** Not extracting at all removes the unsafe-extraction risk. Skipping `users.dat` keeps
  demographics out of scope by construction, not by convention.
- **Cost:** The archive is held in memory (about 25 MB for ml-1m, which is fine).

### D6. Always compute SHA-256; verify the publisher MD5 only from a real `.md5` file. *(Active)*
- **Decision:** `prepare` records the archive's SHA-256, size, path and timestamp. If
  `ml-1m.zip.md5` sits next to the archive (`make download-ml1m` fetches it), the MD5 is checked
  and a mismatch is fatal. No checksum value is hard-coded.
- **Why:** The prompt forbids inventing facts, and a remembered checksum is an unverified fact.
  The publisher's file is the source of truth.

### D7. The fixture uses the exact MovieLens 1M file format. *(Active)*
- **Decision:** `fixtures/demo/` holds `movies.dat` (Latin-1) and `ratings.dat` in the `::`
  format, and fixture mode goes through the same parser and validator as ml-1m.
- **Why:** CI and the tests then exercise the real ingestion path, not a separate synthetic
  loader that could drift.

### D8. Fixtures are committed files, and a test proves they regenerate byte-for-byte. *(Active)*
- **Decision:** `make fixture` regenerates `fixtures/demo` from seed 42.
  `test_fixture_regenerates_byte_identical` fails if the committed files and the generator
  disagree.
- **Why:** Reviewers can read the data. The generator is the provenance, and the test is the
  determinism proof.

### D9. Remove exact duplicates, reject conflicts, keep re-ratings. *(Active)*
- **Decision:**
  - Identical `(user, item, rating, timestamp)` rows are collapsed deterministically (the
    duplicate count is reported).
  - The same `(user, item, timestamp)` with *different* ratings is a conflict. **Every** row of
    that key is rejected and logged.
  - The same pair at *different* timestamps is kept as a re-rating. At any cutoff, only the
    latest rating known before the cutoff counts (`latest_per_pair`, `history_from_state`).
- **Why:** The prompt says "never silently cherry-pick" and "do not deduplicate using the
  eventual final rating".
- **Cost:** A conflicting pair is lost entirely. Its count is visible in `data_profile.json`.

### D10. Canonical order is (timestamp, user, item), never file order. *(Active)*
- **Why:** The fixture's `ratings.dat` is deliberately shuffled, and a test proves the
  pipeline does not depend on file order.

---

## Split and evaluation protocol

### D11. One global chronological split with a frozen, hashable manifest. *(Active)*
- **Decision:** Cutoffs are the timestamps at cumulative event fractions 0.60, 0.75 and 0.875.
  A = `ts < T0`, B = `[T0, T1)`, C = `[T1, T2)`, D = `ts ≥ T2`. Every event that shares a
  timestamp lands in the same window. `split_manifest.json` stores the cutoffs, the actual
  fractions, per-window counts, the input-events SHA-256 and the config digest.
- **Why:** A global time split stops later events from leaking into earlier fits, which
  per-user leave-last-out splits allow. Wall-clock time goes into `ingestion.json`, not the
  manifest, so the manifest is reproducible byte-for-byte.
- **Cost:** MovieLens 1M has most ratings in 2000, so later windows hold fewer, longer-tenured
  users. The decision log reports this rather than hiding it.

### D12. Everything learned globally comes from window A. *(Active)*
- **Decision:** The frozen catalog (movies with at least one A rating), the genre vocabulary,
  popularity counts, the tie-break order and the item-CF similarities are all fit on A.
  `fit_catalog` and `fit_baselines` raise `LeakageError` if any fit input reaches `T0`.
- **Why:** This follows the prompt's leakage rules. A test flips every D rating and asserts that
  the fitted catalog and the similarity matrix do not change.

### D13. Exactly one primary decision per viewer per window, chosen without looking ahead. *(Active)*
- **Decision:** A viewer's decision is the first timestamp group in the window where they have
  at least 3 distinct prior rated items and at least 1 prior positive in the catalog, judged
  from strictly earlier events. All events at the decision timestamp are held out together.
  Targets are the eligible items whose *first* rating in the next 5 timestamp groups (never
  crossing the window end) is 4 or higher. Seen items are excluded; positives outside the
  catalog are counted separately.
- **Why:** One example per viewer stops heavy raters from dominating the score and keeps paired
  bootstrap resampling clean. Choosing the timestamp without looking at its labels avoids
  picking easy examples.
- **Cost:** Bulk-rating sessions (many ratings in one second) make "next 5 groups" noisy as a
  stand-in for watch order. The available horizon length is logged per decision.

### D14. Cold start is a separate cohort, and zero-target decisions are logged, not scored. *(Active)*
- **Decision:** A viewer whose first-ever event falls inside the window gets a cold decision with
  an empty history, reported separately. Primary decisions with no eligible positive targets are
  counted (`primary_zero_eligible_targets`) and kept out of positive-conditioned metrics for
  every method alike.
- **Why:** Mixing no-history and history-bearing users into one headline score would hide both
  behaviours. Every method is scored on the same denominator.

### D15. The locked test window D is unreachable in Milestone 1. *(Active)*
- **Decision:** `build_decisions(..., "D")` raises `LockedWindowError` unless
  `allow_locked=True`. The CLI only accepts `--window C`, and the report records
  `locked_test_opened: false`.
- **Why:** Model selection must never see D. Opening D will need `make final-test CONFIRM=1`
  in Milestone 5, after a freeze manifest exists.

### D16. Missing MovieLens data is a hard error, never a silent substitution. *(Active)*
- **Decision:** `make prepare DATA=ml-1m` without an archive exits with code 2 and a message
  that the gate stays pending. Fixture reports carry a "NOT a research result" banner in the
  JSON, the Markdown and the CLI output.

---

## Baselines

### D17. Every method uses the same tie-break: score desc, then A-popularity desc, then item ID asc. *(Active)*
- **Decision:** `Catalog.tiebreak` ranks items by (A positive count desc, item ID asc), and every
  ranker sorts by `(-score, tiebreak)`. Popularity itself is therefore "count desc, item ID
  asc", as the prompt specifies.
- **Why:** The content baseline has huge tie groups, because many movies share a genre set. An
  item-ID tie-break would give an arbitrary order; a popularity tie-break is deterministic and
  sensible. Using one rule for all methods keeps comparisons fair.
- **Cost:** Inside its ties, the content baseline borrows a little popularity signal. This is
  stated here, so it isn't hidden.

### D18. Fixed budget of 100 candidates per method, with popularity backfill flagged as "unsupported". *(Active)*
- **Decision:** Each standalone method returns exactly `min(100, eligible)` unique unseen items.
  Items with no signal from the method (for example zero CF similarity) are filled in
  tie-break order and flagged `supported = False`. Seen items are masked *before* selection.
- **Why:** Recall@100 is only comparable if every method gets the same budget. The flag keeps
  explanations honest: a backfilled item never claims to be "more like" anything.

### D19. In the hybrid, only supported candidates vote in reciprocal rank fusion. *(Active)*
- **Decision:** The hybrid takes the top 100 from item-CF, content and popularity. It adds
  `weight / (60 + rank)` only for each source's *supported* items, deduplicates, sorts by
  (fused desc, tie-break), backfills from popularity if short, then truncates to 100. Every
  candidate keeps its per-source ranks (`provenance`). Weights start equal. An empty history
  returns the popularity list, flagged `fallback = True`.
- **Why:** If padded lists voted, popularity would be counted two or three times under other
  sources' names.
- **Observation (fixture only, not a research claim):** On the fixture's window C, the
  equal-weight hybrid scores *below* item-CF on nDCG@10 (−0.023, 95% CI [−0.042, −0.003]).
  Equal-weight fusion seems to dilute CF with weaker sources. Whether that holds on MovieLens is
  an open question for C (see P1). Weights must be tuned on C only.

### D20. Model input is the 50 most recent positives; exclusions use the full history. *(Active)*
- **Why:** This bounds the cost for heavy raters and matches the prompt's "most recent 50
  positive items for model features". Exclusions must never be truncated, or a seen movie
  could be recommended again. The cap applies to every method equally.

### D21. Item-CF builds shrunk-cosine similarities block by block and keeps the top 100 neighbours per row. *(Active)*
- **Decision:** `C = Xᵀ X` is computed in blocks of 512 item rows on a sparse binary like
  matrix. The score is `c / √(cᵢᵢ cⱼⱼ) · c / (c + 10)`, the diagonal is zeroed, and zero-support
  items get no neighbours. A candidate's score is the mean of `S[liked, j]` over all liked
  items. Truncation and memory figures are recorded in the report.
- **Why:** This is the prompt's formula. Blocking keeps peak memory proportional to the block
  size rather than to `n_items²`, which matters for ml-25m later.
- **Cost:** After per-row truncation the matrix is no longer symmetric; the score always uses
  the liked item's row. The explanation names the liked title with the strongest actual
  contribution.

### D22. Retrieval is exact (sorting the full catalog), not approximate. *(Active)*
- **Why:** The catalog is about 3.7k items. Exact ranking costs well under a millisecond per
  decision, and on a synthetic 665k-row, 3.7k-item archive the whole fit-plus-evaluation took
  5.3 s. An ANN index would add a quality question without saving anything. Revisit only if
  M2/ml-25m measurements show a bottleneck, and measure ANN agreement separately from quality.

---

## Metrics and reporting

### D23. Metrics are positive-conditioned and exact, and duplicates are errors. *(Active)*
- **Decision:**
  - nDCG@10 uses binary gain, with the ideal computed over `min(10, |targets|)` positions.
  - Recall@100 is "targets in the pool / all eligible targets".
  - A retrieval miss scores 0.
  - A duplicate in a ranked list raises `DuplicateItemsError`.
  - Long-tail exposure counts slots outside the top `ceil(20%)` of the catalog by A popularity
    (ties broken by item ID).
  - Diversity is mean pairwise `1 − genre cosine`. Slates with fewer than two genre vectors are
    reported as undefined and kept out of the mean.
- **Why:** This is the prompt's metric contract. The worked example (nDCG ≈ 0.38685) runs in the
  tests and in every report.

### D24. Uncertainty comes from a paired bootstrap over viewers: 1,000 resamples, seed 42. *(Active)*
- **Why:** With one decision per viewer, resampling decisions is resampling viewers. Pairing on
  the same decisions removes between-viewer variance from method comparisons. Relative lift is
  reported only when the baseline is non-zero.

### D25. Public reports are aggregate only; per-decision records stay local and carry no viewer IDs. *(Active)*
- **Decision:** `reports/<data>/baselines_C.{json,md}` hold aggregates. Per-decision rows go to
  `local/<data>/runs/` (git-ignored) with cohort, bucket and metrics, but no user IDs.
- **Why:** MovieLens terms forbid redistribution, and rating histories are personal data.

---

## Product and demo

### D26. In M0/M1 the demo is a deterministic command-line trace built from the same functions as the evaluation. *(Active)*
- **Decision:** `make demo` fits on fixture window A and prints feeds for three fictional
  profiles (Nova, Juno, Blank start), each with scores, per-source ranks and explanations. It
  also shows Popular with the same exclusions, overlap@10, and an exhausted-catalog case.
- **Why:** M0's gate is "a new user can get a deterministic list even without MovieLens". Using
  the evaluation code path keeps training and serving in parity. The FastAPI service and React
  UI belong to M4.

### D27. The fixture has 1,200 viewers (first draft: 500). *(Active)*
- **Why:** With 500 viewers, window C had only 83 viewers. That was too thin for a stable
  bootstrap or a readable demo. With 1,200 there are 191 viewers and 184 evaluable decisions.
  The fixture is still a pipeline check, never evidence.

---

## MovieLens 1M findings (window C)

### D28. Checksum files are parsed by digest, not by position. *(Active)*
- **Decision:** `parse_md5_file` accepts any file with exactly one 32-hex digest. That covers
  GNU (`<hex>  name`) and BSD (`MD5 (name) = <hex>`) formats.
- **Why:** The GroupLens `ml-1m.zip.md5` is BSD-style. The first parser took the first token
  (`MD5`) and would have rejected a valid archive. This was caught before the first ml-1m run;
  the test `test_md5_file_formats` covers both formats.

### D29. Popularity is the baseline to beat on MovieLens 1M, and the signup cohort explains why. *(Active, evidence)*
- **Evidence:** In `reports/ml-1m/baselines_C.md` (1,174 decisions), popularity scores 0.1025
  nDCG@10 and item-CF scores 0.0734 (diff −0.029, 95% CI [−0.038, −0.021]). By slice:
  - 1–4 prior likes (n = 710): −0.048 [−0.060, −0.035]
  - 20+ prior likes (n = 407): +0.003 [−0.009, +0.013], a tie
  - The hybrid equals item-CF (+0.0004, CI [−0.006, +0.006]).
- **Interpretation:** Because MovieLens 1M is concentrated in 2000, the global time split makes
  window C (2000-11-26 to 2000-12-17) mostly new viewers in their first rating session.
  MovieLens's signup flow showed popular titles, so their next ratings follow popularity. This
  is a property of the data and the protocol, not a bug: the hand-worked CF tests pass, and on
  established viewers CF matches popularity while covering about 5× more of the catalog
  (Coverage@10 0.179 vs 0.034).
- **Consequences:**
  1. Milestone 2's tower is compared against popularity *and* item-CF on the same 1,174
     decisions.
  2. The 20+ slice gets equal billing in every comparison.
  3. The protocol is **not** changed after seeing this result (no switching to a per-user split,
     no dropping the signup cohort). Any alternative cohort definition must be declared before
     it is run and reported alongside this one.
  4. Hybrid weights stay equal until M3 tunes them on C. A popularity-heavier weighting is an
     obvious candidate, to be tested and not assumed.
- **Also noted:** the windows are short (B is 6 days, C is 3 weeks) because of how ratings are
  spread over time. The genre-only content baseline is weak (nDCG@10 0.023); genres alone are a
  poor signal here.

## Two-tower retrieval (Milestone 2)

### D30. PyTorch is a runtime dependency, CPU-only on Linux. *(Active)*
- **Decision:** `torch>=2.4` (2.15.0 locked). `[tool.uv.sources]` sends Linux to the official
  CPU wheel index, so CI never downloads CUDA. macOS uses the standard wheel.
- **Why:** M2 needs a jointly trained model (D2 deferred torch until now).

### D31. One training row per (viewer, timestamp group); the target is re-drawn each epoch. *(Active)*
- **Decision:** A row is a viewer's rating session inside window A that contains at least one
  positive and has at least one earlier positive. Each epoch draws one target uniformly from that
  session's positives. Rows are stored as offsets into per-viewer arrays (`TrainRows`), so no
  prefix is ever copied. Skipped sessions are counted: no positive, or no earlier positive.
- **Why:** MovieLens has huge bulk-rating sessions (up to 30 ratings in one second). One row per
  *event* would weight a viewer by how many movies they rated in one sitting, and would make
  same-second ratings both features and targets. This is the prompt's "sample distinct time
  groups".
- **Cost:** Training assumes one rating per (user, item) in A and raises `DataError`
  otherwise. This holds for MovieLens and the fixture.

### D32. Training and serving share one feature encoder, and a test proves parity. *(Active)*
- **Decision:** Training rows and evaluation decisions both become a `UserContext`: liked
  movies newest first (ties broken by item ID), capped at 50; disliked movies; and counts. One
  function, `encode_contexts`, turns contexts into tensors. `test_train_serve_parity` rebuilds
  300 training rows through the *serving* path (`history_from_state` → `user_context`) and
  asserts the tensors are bit-identical.
- **Why:** Train/serve skew is the classic silent failure in two-tower systems. Both paths also
  use the catalog's float64 genre array; an earlier draft used the model's float32 copy in
  training, which would have broken bit-equality.

### D33. Input embeddings are tied, there is no user ID, padding is masked, and "unknown" is reserved but unused. *(Active)*
- **Decision:** The user tower pools the item tower's *input* representation: a 32-d ID
  embedding plus a bias-free 32-d genre projection. The two MLPs are separate. Index 0 is
  padding (zero vector, masked out of every mean). Index 1 is reserved for "unknown" and is
  never fed: non-catalog movies are dropped before encoding, as every baseline does. The ablation
  `tower_long_only` removes the recent-five pool.
- **Why:** With no user ID, a brand-new visitor who picks three movies can be scored. Tying
  input embeddings gives sparse movies two sources of gradient. Feeding an "unknown" vector that
  is never trained would inject noise at serving time. `test_padding_does_not_change_user_vectors`
  checks that 40 extra padding slots change nothing.

### D34. In-batch sampled softmax with explicit negative masking and logQ correction. *(Active)*
- **Decision:** The loss is cross-entropy over cosine/τ logits (τ = 0.1), with the diagonal as
  the positive. A batch column is masked out as a negative for row i when any of these holds:
  - it is the same movie as another row's target;
  - it is another positive from row i's own session;
  - row i already liked it;
  - nobody had rated it yet at row i's timestamp.

  Rows left with no negatives are counted, and they contribute zero loss. Logits subtract
  log q(item), where q is the item's probability of being a batch target under our sampling
  (Yi et al., 2019).
- **Why:** In-batch negatives are drawn in proportion to popularity, so without correction the
  model learns to *push popular movies away*. On MovieLens, popularity is the strongest signal
  (D29). `tower_no_logq` is trained and reported as the ablation that measures this.

### D35. Epochs are chosen on an internal window-A holdout, then the model is refit on all of A. *(Active)*
- **Decision:** T_es is the timestamp at 90% of A's events. Training uses rows before T_es; up
  to 5,000 fixed rows in [T_es, T0) are scored each epoch by full-catalog Recall@100, with seen
  and not-yet-available movies masked. Training keeps the best epoch, with patience 2 and at
  most 8 epochs. The model is then re-initialised with the same seed, refit on *all* A rows for
  that many epochs, and exported. Nothing from B, C or D is read.
- **Why:** This is the prompt's protocol. Choosing epochs on C would spend validation data on a
  training detail.

### D36. CPU, 4 threads, deterministic algorithms; MPS is not used. *(Active)*
- **Decision:** `torch.use_deterministic_algorithms(True)`, `set_num_threads(4)`, seeds 42 (and
  43 for the second-seed check). `test_training_is_deterministic` checks bit-identical item
  matrices from two runs.
- **Why:** The model is small (158,944 parameters on ml-1m; about 99 s to train on CPU), so
  CPU is fast enough. MPS is
  available on this Mac but untested, and the prompt says to enable it only when tested.
  Bit-identity is only claimed for the same machine, thread count and torch version; other
  hardware may differ in float summation order.

### D37. Bundles carry their own integrity checks; retrieval is exact. *(Active)*
- **Decision:** A bundle folder holds `model.pt`, a contiguous float32 L2-normalised
  `item_matrix.npy`, the ordered `item_ids.npy`, and `bundle.json` (config, feature schema,
  catalog digest, input hash, code revision, SHA-256 of every file). `load_bundle` rejects:
  - a checksum mismatch;
  - a different catalog or schema;
  - a bundle trained on other data (checked by `retrieve-eval`).

  Exports are written to `.tmp` and swapped in only when complete. Scoring is a dense dot
  product over the whole catalog (D22), and a test compares it with a brute-force reference.
- **Why:** This sets up M4's versioned serving bundle and rollback. At about 3.6k × 64 floats,
  the index is roughly 0.9 MB, so ANN would add risk without saving time.

### D38. Fused retrieval and a C-only selection rule that prefers the simpler system. *(Active)*
- **Decision:**
  - `fused` is reciprocal rank fusion of tower, item-CF, genre and popularity, top 100 each,
    equal weights, truncated to 100. Union size and per-source contributions are logged.
  - The recommended system is the best on window-C nDCG@10, *unless* a simpler system's paired
    difference from it has a 95% CI that includes zero; then the simplest such system wins.
    Simplicity order: popularity < content < item-CF < hybrid < tower < fused.
- **Why:** The prompt says to favour simplicity when the benefit is negligible or uncertain,
  and to fall back to the best simple system if the tower does not help. Writing the rule into
  code stops it from being chosen after the numbers are seen.

### D39. Milestone 2 result on MovieLens 1M: the tower is the best candidate generator, but it does not beat popularity on feed order. *(Active, evidence)*
- **Evidence:** `reports/ml-1m/retrieval_C.md`, 1,174 window-C decisions, the same for every
  system:

  | Comparison | Recall@100 diff (95% CI) | nDCG@10 diff (95% CI) |
  | --- | --- | --- |
  | tower vs popularity | **+0.028 [+0.010, +0.045]** | −0.004 [−0.013, +0.004] |
  | tower vs item-CF | **+0.077 [+0.059, +0.097]** | **+0.025 [+0.016, +0.034]** |
  | fused vs tower | −0.009 [−0.023, +0.004] | −0.007 [−0.014, +0.001] |
  | tower vs long-only tower | n/a | +0.004 [−0.003, +0.011] |
  | tower vs tower without logQ | n/a | **+0.061 [+0.053, +0.069]** |
  | second seed (43) vs seed 42 | n/a | −0.004 [−0.011, +0.002] |

- **Decisions taken from this (window C only):**
  1. **Retrieval stage for M3 = the two-tower model (`tower`).** It puts more future likes
     into the 100-candidate pool than any other system, with intervals that exclude zero. It
     also covers 6.7× more of the catalog than popularity in the top ten (0.229 vs 0.034).
  2. **Feed order, if we stopped today = popularity.** The coded rule (D38) picks popularity:
     it has the highest nDCG@10, and the tower's −0.004 is indistinguishable from zero. This is
     the "fall back to the best simple system" case. M3's question becomes whether a ranker
     over the tower's candidates can beat popularity's order.
  3. **logQ correction stays on.** Without it the tower collapses (nDCG@10 0.037), as D34
     predicted: uncorrected in-batch softmax pushes away exactly the popular titles that
     MovieLens viewers rate next.
  4. **Recent-history pooling stays in, but no benefit is claimed.** It helped a lot on the
     A holdout (Recall@100 0.587 vs 0.485), but on C the nDCG@10 gain is +0.004 with a CI that
     spans zero, and Recall@100 is essentially equal. The taste-shift slice in M3 is where to
     test it properly.
  5. **Equal-weight 4-source fusion is not adopted.** It is no better than the tower alone.
- **Diagnostics:**
  - The second seed agrees within noise, so the result is not one lucky initialisation.
  - The tower misses every target (no target in its top 100) on 233 decisions. 183 of those
    are viewers with 20+ likes (45% of that slice), against 42 of the 710 newer viewers. Missed
    targets are less popular (mean popularity percentile 0.25 vs 0.12; 54% vs 78% in the head).
    The tower leans towards popular titles and struggles with heavy viewers' niche picks.
  - In that 20+ slice it trails item-CF by 0.014 nDCG@10 (CI [−0.028, −0.000]).
  - Hit@10 overlap with item-CF is partial: 260 decisions are hit only by the tower and 124
    only by item-CF. The two are complementary, which motivates M3 ranker features that use
    both.
- **Also measured:** the exact index is 915,200 bytes (3,575 × 64 float32). Each variant
  trains in 96–109 s on 4 CPU threads, and every variant used the 8-epoch cap except seed 43
  (7), so longer training may help; that is an M3 tuning question. Peak RSS (467 MB) is
  for the whole training process, not per variant.

## Learned ranking (Milestone 3)

### D40. The ranker reorders the two-tower's top 100, not the fused pool. *(Active)*
- **Decision:** every pool-based system in M3 reorders the same 100 candidates: the
  `tower` bundle's top 100 unseen titles. The ablation without recent history uses the
  `tower_long_only` pool instead.
- **Why:** D39 chose the tower as the retrieval stage. It has the highest Recall@100, and
  fused retrieval was no better (−0.009, CI spans zero). A reranker cannot add recall:
  reordering a fixed pool leaves Recall@100 unchanged. The validation runner asserts this
  equality for every decision and every reranker.
- **Note:** the spec's table asks for "fused + ranker". The executed system is "tower +
  ranker", and the report uses that name. Unrun variants are left out, not shown as zero.

### D41. Ranking features come from frozen window-A models through the serving path. *(Active)*
- **Features (17):**
  - Tower: score and rank.
  - Item-CF: score, max similarity to a liked title, number of supporting liked titles, rank,
    and an in-top-100 flag.
  - Genre: score, rank, and an in-top-100 flag.
  - Popularity: log of A-window count, rank, and an in-top-100 flag.
  - Genre affinity to the viewer's last 5 likes, and to their low-rated titles.
  - Log of the viewer's like count and rating count.
- **Missing signals** use explicit defaults plus flags. A candidate with no CF evidence gets
  score 0, rank = catalog size + 1, and flag 0.
- **Excluded:** no viewer IDs, no item IDs, and no statistics from after the decision.
- **Why:** the spec requires the exact serving path. `pool_features` is the same function
  the validation and (later) serving code call, and a test checks that its pool equals the
  tower's top 100.

### D42. Labels, groups and early stopping use window B only. *(Active)*
- **Groups:** one group per evaluable window-B decision, with candidates labelled 1 if they
  are a target (a 4–5★ rating in the next 5 timestamp groups), else 0. Unrated candidates are
  unjudged proxy negatives.
- **Identical-label groups:** these are counted and omitted from fitting only. On ml-1m that
  is 117 of 1,206 groups, all because no target was in the pool. They stay in every
  evaluation.
- **Early stopping:** B decisions are split by time, 80/20, with groups kept whole. The
  number of rounds is chosen by nDCG@10 on the later part; the model is then refit on all
  usable B groups.
- **Model:** XGBoost `rank:ndcg` with small trees: depth 4, eta 0.05, at most 500 rounds,
  seed 42.

### D43. XGBoost trains in its own process; the feed scores trees with NumPy. *(Active)*
- **Problem found:** on macOS, the PyTorch wheel bundles its own OpenMP runtime and the
  XGBoost wheel links Homebrew's. Loading both in one process aborts with OMP Error #15.
- **Rejected:** `KMP_DUPLICATE_LIB_OK=TRUE`. OpenMP itself documents it as unsafe, saying it
  "may cause crashes or silently produce incorrect results".
- **Decision:**
  - `ranking/xgb_fit.py` fits XGBoost in a child process that never imports torch; this is
    checked at runtime and by a test.
  - The saved JSON model is scored by `ranking/trees.py`, about 80 lines of NumPy that follow
    XGBoost's split rules.
  - Every fit compares the two on every training row and refuses to write a bundle if they
    differ by more than 1e-5. On ml-1m the largest difference is 2.4e-7.
- **Consequences:**
  - The feed path (and the future API) never imports XGBoost, which also keeps training out
    of the serving process, as the spec asks.
  - On macOS, XGBoost needs `brew install libomp`.
  - On Linux, the lockfile uses `xgboost-cpu`, which avoids a 300 MB CUDA download.

### D44. Taste-shift slice: a behavioural proxy fixed on B. *(Active)*
- **Definition:** for a viewer with at least 10 prior likes, the total variation distance
  between the genre mix of their 5 most recent likes and that of their older likes.
- **Threshold:** a decision counts as "shift" when this distance is at least the 75th
  percentile measured on window B (0.578 on ml-1m, from 145 defined B decisions). The
  threshold is stored in the ranker bundle and reused unchanged on C.
- **Limits:** this is a proxy from rating histories, not a claim about anyone's real taste.
  Most C viewers have fewer than 10 likes, leaving 737 of 1,174 undefined, so the shift
  slice is small (n = 110).

### D45. Milestone 3 result on MovieLens 1M: the learned ranker helps the tower but only ties popularity. *(Active, evidence)*
- **Evidence:** `reports/ml-1m/validation_C.md`, 1,174 window-C decisions, the same for
  every system:

  | Comparison (nDCG@10) | Diff | 95% CI |
  | --- | ---: | --- |
  | ranker vs tower order | **+0.0092** | [+0.0039, +0.0146] |
  | ranker vs fusion order of the same pool (no-learning reference) | **+0.0164** | [+0.0098, +0.0233] |
  | ranker vs popularity order of the same pool | **+0.0067** | [+0.0005, +0.0130] |
  | ranker vs item-CF | **+0.0342** | [+0.0251, +0.0428] |
  | ranker vs popularity | +0.0051 | [−0.0017, +0.0117] |
  | ranker without CF features vs popularity | +0.0027 | [−0.0040, +0.0094] |
  | ranker without recent history vs popularity | +0.0065 | [+0.0002, +0.0129] |
  | ranker vs ranker without CF features | +0.0023 | [−0.0009, +0.0057] |
  | ranker vs ranker without recent history | −0.0015 | [−0.0064, +0.0038] |

- **What this shows:**
  1. **The learned ranker is worth having over fusion order.** It beats the no-learning
     reference and the tower's own order with intervals above zero, which answers P4.
  2. **No ranker variant clearly beats plain popularity.** Only the no-recent variant's
     interval clears zero, and only just (lower bound +0.0002). That is one of three
     ranker-vs-popularity comparisons, so it is weak evidence.
  3. **The gain is for newer viewers.** With 1–4 prior likes (n = 710), the ranker beats
     popularity by +0.012 [+0.005, +0.020]. With 20+ likes (n = 407) it is −0.006
     [−0.019, +0.005].
  4. **The features it relies on most are popularity rank, log popularity and tower rank,**
     by gain. It effectively learns when to trust the tower over raw popularity.
  5. **Breadth:** the ranker's top tens cover 5.3× more of the catalog than popularity's
     (Coverage@10 0.181 vs 0.034), and 6.6% of its slots are long-tail titles, against 0%.
  6. **Recent history is not supported** (P3). The ablations are flat overall, and on the
     taste-shift slice (n = 110) the long-only tower is, if anything, ahead (−0.0085 for
     adding recent pooling, CI [−0.037, +0.018]).
- **Selection (coded rule D38, applied on C):** the rule picks **`ranker_no_cf`**.
  `ranker_no_recent` is best, and `ranker_no_cf` is the simplest system whose difference from
  it spans zero.
  - **Disclosed post-hoc change:** the first run listed only the full ranker as a learned
    candidate, and the rule chose popularity. After seeing that an ablation scored highest,
    I widened the candidate list to every executed system. That is the natural reading of
    D38, but the change came after seeing the results.
  - **Caveat:** "indistinguishable from the best" does not chain. `ranker_no_cf` is also
    indistinguishable from popularity (+0.0027, CI [−0.0040, +0.0094]); the report now prints
    this caveat next to the recommendation.
- **What goes forward:** **tower → ranker without CF features** as the M4 feed pipeline, with
  popularity kept as the baseline to beat on the locked test (P6). This system:
  - is as accurate as the best variant;
  - shows far more of the catalog than popularity;
  - helps new viewers measurably;
  - needs no item-CF model at serving time.

  Whether it beats popularity is exactly the question the untouched window D will answer
  once, in M5.

## Serving the product (Milestone 4)

### D46. The service serves the pipeline chosen on C, on fictional data publicly and MovieLens only locally. *(Active)*
- **Pipeline:** two-tower top 100 → `ranker_no_cf` (D45), set in `configs/default.toml`
  under `[serving]`. Popularity is always available as the labelled fallback.
- **Datasets:**
  - The fixture is the shareable demo, with the fictional profiles Nova and Juno or a blank
    start.
  - On ml-1m (local only), the only option is a blank start. A visitor can never pick a
    MovieLens user, and no MovieLens history is exposed.
- **Training never runs in the HTTP process.** The API loads PyTorch for the tower and scores
  the ranker with the NumPy tree evaluator, so XGBoost never loads (D43).

### D47. Immutable releases, verified before promotion, with a known-good fallback. *(Active)*
- **Release contents:** `make release` copies the tower and ranker bundles into
  `local/<data>/releases/<id>/`, alongside a `release.json` that records:
  - the bundle IDs and the data hash;
  - the code revision;
  - the SHA-256 of every file.
- **Pointers:** `CURRENT` and `PREVIOUS`.
  - **Promotion** loads and cross-checks everything before switching: file checksums, the
    catalog digest, tower/ranker pairing and the data hash.
  - **At startup** the server tries CURRENT, then PREVIOUS (reporting `degraded`), then
    popularity only.
  - **Rollback:** `make rollback`.
- **Baselines** are not copied into the release. They are refit at startup from the hashed
  window-A data, and the release records that hash. On ml-1m, server startup including
  this refit and release verification took 2.6 s.
- **Evidence:** `test_bad_release_falls_back_to_previous_then_recovers` writes a corrupted
  release and checks that promotion refuses it. It then forces the corrupted release live,
  checks that the server keeps serving the previous one as `degraded`, rolls back, and
  checks that readiness returns to `ready`.

### D48. Session state: SQLite, idempotent events, optimistic versions, latest-only undo. *(Active)*
- **Storage:** one table for sessions and one for events, with primary key
  `(session, event_id)`. Each write runs in a `BEGIN IMMEDIATE` transaction.
- **Event rules:**
  - A retried event with the same body replays without applying twice.
  - The same ID with a different body is a 409.
  - Every write carries the state version the client saw; a mismatch is `409 stale_state`.
  - Undo applies only to the most recent applied event, and repeating it is a no-op.
- **Tokens:** the browser holds a random token in an HttpOnly, SameSite=Strict cookie. The
  database stores only its SHA-256. Writes with a foreign `Origin` header are rejected.
  Sessions expire after 120 idle minutes.
- **A hide is an exclusion only.** It is not a rating and not a dislike of the title's genre,
  as the spec requires. A like is appended to the profile and used on the next request,
  with no retraining.

### D49. Tonight: a bounded, visible blend, with an exact identity at strength 0. *(Active)*
- **Candidates:** the usual 100 (in ranker order), plus up to 50 unseen titles of the chosen
  genre in popularity order that were not already among them. The extras are added before
  truncation, so a genre absent from the usual pool still gets a chance.
- **Score:** `(1 − a) · rank_score + a · genre_match`, where `rank_score = 1 − i/100` for
  the usual list and 0 for the extras. `a` is in [0, 1] and defaults to 0.5.
- **At `a = 0`, or with no genre,** the code returns the usual list object itself, so IDs and
  order are identical by construction. The tests and Playwright check this.
- **Scope:** Tonight never writes state; Clear tonight just returns to For you. It is an
  explicit control, not inferred mood.

### D50. Explanations: retrieval provenance, measured by leave-one-out; no per-title ranker attribution. *(Active)*
- **"More like X":** for each recommended title, the server recomputes the tower's user
  vector with each liked title removed. X is the like whose removal lowers that title's
  tower score the most. If no removal lowers it, the card says "Fits your likes as a whole"
  instead of naming a title.
- **The XGBoost ordering is described, not attributed** ("Ordered by the learned ranker"),
  because per-title attribution of a nonlinear model would be an invented causal claim.
- **Signals and fallbacks:** cards also show raw signals (tower rank, popularity rank,
  recent-genre affinity). Fallback lists say plainly that they are popularity.

### D51. Fallbacks are explicit; monitoring is aggregate. *(Active)*
- **Fallback reasons:** `no_likes`, `model_unavailable`, `timeout` (personalized scoring over
  1.5 s) and `model_error`. Each one is labelled in the response and the UI, and counted.
- **`/v1/metrics`:** counts feeds by mode, fallbacks by reason, empty and short slates,
  feedback applied or replayed, and client errors by code. It also reports latency
  percentiles, plus a `slate:excluded_item_leak` counter that must stay 0.
- **Privacy:** no tokens or user IDs in metrics or logs.

### D52. Web UI and end-to-end tests. *(Active)*
- **Stack:** React 19 + TypeScript + Vite, served as static files by the same FastAPI
  process, so the cookie stays same-origin.
- **Artwork:** original SVG generated from the item ID and genre; no third-party images.
- **Accessibility:** keyboard tabs (arrow keys), Escape to close the explanation, a live
  region for updates, and visible focus. On narrow screens the grid uses two columns and
  the explanation becomes a bottom sheet.
- **Stale responses:** responses from superseded requests, or for an older state version,
  are dropped.
- **Playwright** is pinned to 1.64.0, the version whose Chromium build was already cached on
  this Mac. That avoids a browser download; CI installs its own.
- **Port:** the default is 8765, because port 8000 was already in use locally.

### D53. Milestone 4 latency on MovieLens 1M (local, HTTP included). *(Active, evidence)*
- **Report:** `reports/ml-1m/benchmark.md`. Apple M4, one uvicorn worker, 1 torch thread.
- **Mix:** 40 sessions (25% cold); 50 warm-up requests; then 500 measured requests at each
  concurrency.

  | Concurrency | p50 | p95 | p99 | req/s | Failures |
  | ---: | ---: | ---: | ---: | ---: | ---: |
  | 1 | 2.37 ms | 2.54 ms | 2.65 ms | 510 | 0 |
  | 4 | 6.22 ms | 7.39 ms | 11.19 ms | 804 | 0 |

- **Warm personalized p95 at concurrency 4 is 7.55 ms,** well under the spec's 150 ms
  target. All fallbacks in the run were cold sessions (`no_likes`).
- **Server-side p50 stages:** retrieval 0.9 ms, features 1.3 ms, ranking 1.5 ms,
  explanation 0.9 ms.
- **Limits:** throughput rises only from 510 to 804 req/s at concurrency 4, because one
  Python worker is mostly serialised by the GIL. This is one machine over loopback: not a
  capacity test, and not comparable to production traffic.

### D54. Containerised demo: fixture only, models trained at build time. *(Active, verified)*
- **Image:** a multi-stage `Dockerfile` (Node build of the UI, then Python 3.12 with
  `uv sync --locked`). It trains the fixture models during the build, so no MovieLens data or
  trained MovieLens artifacts enter the image; `local/` is excluded by `.dockerignore`. The
  only ml-1m content is the aggregate `reports/ml-1m/` that the Evidence tab shows. It runs
  as a non-root user and has a readiness health check.
- **Verified on 2026-12-13** with the default Colima VM (Docker 29.2.1, arm64):
  - `docker build -t reelshift-demo .` succeeded; the fixture release `r-15eb498cbb` verified
    inside the build.
  - The container reached `healthy`, runs as user `reelshift`, and serves the UI (200).
  - Over HTTP: `/health/ready` is `ready`; a Nova session gets a personalized feed with
    explanations; Tonight at strength 0 equals For you; a cross-origin write gets 403.
  - `reelshift demo` inside the container: all 17 checks ok.
  - A file search found no MovieLens data in the image, only the fictional fixtures.
- **Cost:** the image is 2.6 GB, mostly PyTorch. A smaller image would need a CPU-only torch
  wheel on Linux arm64 or exporting the tower to plain NumPy; not done.

## Release (Milestone 5)

### D55. Freeze, then one locked test, guarded in code. *(Active)*
- **`make freeze` locks everything before window D is read.** It copies the five models the
  test scores into `local/<data>/frozen/` and checksums them. Its manifest records:
  - the data hash, config, code revision and seed;
  - the champion and the 12 comparators;
  - the planned comparisons, primary first (champion vs popularity, nDCG@10, paired
    bootstrap over viewers).

  A public copy without file paths goes to `reports/<data>/frozen_manifest.json`.
- **Freeze refuses a stale choice.** If `validation_C.json` was produced by different code,
  config or data, freeze refuses, so the champion is always the one this exact code chose
  on C. This rule caught real drift: Milestone 4 had changed `src/`. Re-running
  validation reproduced every window-C number exactly (leaderboards, bootstrap intervals,
  selection), and only then was ml-1m frozen.
- **`make final-test` needs `CONFIRM=1`.** It refuses if anything differs from the
  manifest: data, config, code revision, any frozen file, or an extra file. The attempt is
  written to disk before D is built, so a crash counts as opened. A second run is refused.
  A forced rerun needs a written reason, is numbered, and is labelled "FORCED RERUN" in
  every report. Re-freezing is refused once the test is opened, so the choice cannot be
  re-made after seeing D.
- **Per-decision D records** stay in `local/`; only aggregates are published.
- **Why so strict:** the spec forbids choosing between strategies after reading the locked
  score, and a convention is easy to break by accident. `tests/test_release_protocol.py`
  checks each refusal, including the crash case.
- **The fixture runs the whole protocol** (also in CI), because its data is synthetic. Its
  freeze and test were redone twice during this milestone, after fixes to report wording
  and to the served-release check. That is allowed only because the data is invented; on
  ml-1m, window D has not been opened.

### D56. One summary report, built only from aggregates. *(Active)*
- **`make report`** reads the window-C reports, benchmark, frozen manifest and (once it
  exists) the locked-test report. It writes `reports/metrics.json` and
  `reports/evaluation.md` for MovieLens, or `reports/fixture/…` for the fixture.
- **Labelled status:** until window D is opened, the summary says it is validation-only.
  It refuses inputs that disagree on the decision count, or a locked-test report from a
  different freeze.
- **Online experiment:** the summary also holds the design the spec asks for. Primary metric:
  save events per eligible feed session, with a stated denominator, attribution window,
  unit, guardrails, missing-data handling and stopping rule. It is marked as not run.

### D57. Release hygiene is tested, and the release is verified from a clean copy. *(Active)*
- **`tests/test_release_hygiene.py`:**
  - every relative Markdown link resolves;
  - every `make` command in the docs is a real target;
  - no MovieLens-format files exist outside `fixtures/`;
  - no archives, arrays, model weights, databases or files over 2 MB are present;
  - report JSON has no row-level keys and no list over 500 entries;
  - no secret-shaped strings appear.
- **`make clean-copy`** copies only what a checkout would contain (the `.gitignore` rules),
  then runs setup, check, demo, e2e and report from scratch. On 2026-12-13: 125 files,
  2.6 MB, and every step passed.

### D58. The served release and the frozen champion are checked against each other. *(Active)*
- **The ml-1m champion is the served pipeline.** The freeze records whether the release
  being served is the champion, comparing variant and bundle IDs. On ml-1m they match
  (`ranker_no_cf`, tower `6dfbaba19e77`, ranker `a0046f13c5be`).
- **On the fixture, the C rule picked item-CF** (the full ranker was not distinguishable
  from it). The demo still serves the tower → `ranker_no_cf` pipeline, set once in
  `configs/default.toml` for both datasets, and the manifest records the mismatch.
- **Bug found and fixed while building this:** the first version read the wrong key names
  from `release.json`, so the check always said "no match". A test now builds a real
  release and checks the comparison.

### D59. Locked-test result: the champion ties popularity on quality and wins on breadth. *(Active, evidence)*
- **Run once:** `make final-test DATA=ml-1m CONFIRM=1` ran on 2026-12-14 at 01:08 UTC, on
  the owner's explicit request. It was attempt 1 of 1: no rerun, nothing changed
  afterwards. Report: `reports/ml-1m/final_test_D.md`.
- **Primary:** `ranker_no_cf` vs popularity, nDCG@10 0.0744 vs 0.0708, +0.0037
  [−0.0028, +0.0103]. **Not distinguishable.** The C verdict (+0.0027 [−0.0040, +0.0094])
  held.
- **Other planned comparisons:**
  - Better than the tower's order (+0.0084 [+0.0034, +0.0139]) and the hybrid (+0.0148
    [+0.0073, +0.0219]).
  - Within noise of item-CF (+0.0064 [−0.0018, +0.0138]), fused retrieval (+0.0013) and
    the full ranker (−0.0003).
  - Recent history in the tower: +0.0061 [−0.0006, +0.0125].
- **Breadth:** coverage@10 0.266 vs 0.040 for popularity, and long-tail share 9.8% vs 0%.
- **Not acted on:** `pool_popularity`, the same 100 candidates ordered by popularity, had
  the highest D score (0.0753). It was not the C choice, and changing the choice after
  reading D is exactly what the protocol forbids. The served model stays as frozen.
- **What this means:** the learned stack's demonstrated value on this data is breadth at
  equal accuracy, not higher accuracy than popularity. Any engagement claim would need the
  online experiment in `reports/evaluation.md`.

## Questions that need evidence (Pending)

| # | Question | Where it is answered | Current state |
|---|---|---|---|
| P1 | Does the hybrid beat item-CF on **MovieLens** window C, and with which weights? | M1 on ml-1m, tuning in M3 | **Answered for equal weights:** no difference (+0.0004, CI [−0.006, +0.006]), and both trail popularity (D29). Weight tuning was superseded: M3 learns the combination with a ranker fit on B (D45). |
| P2 | Does the two-tower model beat popularity and item-CF at the same 100-candidate budget? | M2 | **Answered (D39):** yes for Recall@100 against both; for nDCG@10 it beats item-CF and ties popularity. |
| P3 | Long-only vs long-plus-recent user history, overall and on the taste-shift slice | M2 (tower ablation), M3 (slice) | **Answered (D39, D44, D45):** no measurable benefit overall or on the B-defined taste-shift slice (n = 110; CIs span zero). |
| P4 | Is a learned XGBoost ranker worth its complexity over fusion order? | M3 | **Answered (D45):** yes over fusion order (+0.016) and tower order (+0.009); it only ties plain popularity overall. |
| P5 | Exact vs approximate search | M2/scale phase | Exact (D22, D37): a 915 KB index; ANN would save nothing at this size. Revisit for ml-25m. |
| P6 | Final model vs strongest baseline on the locked test | M5 | **Answered (D59):** not distinguishable, +0.0037 [−0.0028, +0.0103] on 1,326 viewers, run once. |
