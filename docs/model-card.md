# Model card: ReelShift feed pipeline

## Summary

| | |
| --- | --- |
| **What it is** | A two-stage movie recommender. A two-tower retriever proposes 100 unseen titles; a gradient-boosted ranker (XGBoost `rank:ndcg`, scored by a NumPy tree evaluator) orders them. |
| **Served variant** | `ranker_no_cf` over the `tower` pool, chosen on validation window C only (D45). Frozen for the locked test on 2026-12-13 (`reports/ml-1m/frozen_manifest.json`). |
| **Training data** | MovieLens 1M explicit ratings (6,040 viewers, 2000–2003), split by time. Tower fit on window A; ranker fit on window B. |
| **Task** | Predict titles a viewer will rate 4 or 5 within their next five rating sessions. |
| **Primary metric** | nDCG@10 on one decision per viewer in a held-out time window. |
| **Status** | Portfolio and research prototype. Not deployed. Chosen on validation window C, then evaluated once on the locked test window D (2026-12-14). |

## Intended use

- Demonstrating a time-honest two-stage recommender with feedback, undo, and an explicit
  "Tonight" control. The demo uses fictional profiles or a blank start.
- Studying offline questions on MovieLens 1M: does a learned retriever or ranker beat
  popularity and item-CF on future ratings, and does recent history help?

**Not intended** for real users, production traffic, or decisions about people. It has no
notion of availability, price, content safety or age suitability. Its quality numbers
predict ratings; they are not engagement, clicks or revenue.

## What is learned and what is fixed

| Part | Learned or fixed | Fit on |
| --- | --- | --- |
| Catalog (titles rated at least once in A) | Fixed by rule | A |
| Popularity order, item-CF neighbours, genre vectors | Counted, not learned | A |
| Two-tower item embeddings and history encoder | Learned (in-batch softmax, logQ correction; epochs chosen on an A-internal holdout) | A |
| Ranker trees (features: tower score and rank, popularity, genre affinity, recency) | Learned (`rank:ndcg`, rounds chosen on a B-internal split) | B |
| Taste-shift threshold | Quantile rule | B, then frozen |
| Champion choice, ablation verdicts | Selection rule (prefer simpler if the CI includes zero) | C |
| Tonight blend `(1 − a) · rank + a · genre match` | Fixed formula, `a` visible and bounded | Not fit |
| Explanations ("More like X") | Measured by leave-one-out on the tower; the ranker is described, not attributed | Not fit |

## Measured performance (MovieLens 1M, validation window C, 1,174 viewers)

| System | nDCG@10 | Recall@100 | HitRate@10 | Coverage@10 | Long-tail@10 |
| --- | ---: | ---: | ---: | ---: | ---: |
| popularity | 0.1025 | 0.3692 | 0.418 | 0.034 | 0.000 |
| item-CF | 0.0734 | 0.3195 | 0.319 | 0.179 | 0.017 |
| two-tower | 0.0984 | 0.3967 | 0.435 | 0.229 | 0.101 |
| **tower → ranker_no_cf (served)** | **0.1052** | 0.3967 | 0.456 | 0.215 | 0.098 |
| tower → ranker (with CF features) | 0.1075 | 0.3967 | 0.459 | 0.181 | 0.066 |

- **Against popularity, the served pipeline is not distinguishable on nDCG@10:** +0.0027,
  95% CI [−0.0040, +0.0094]. What it does measurably add is breadth: coverage@10 of 0.215
  vs 0.034, and 9.8% of slots outside the 20% most popular titles vs 0%.
- **Against item-CF and the tower's own order** the served variant's mean differences are
  +0.0318 and +0.0068. Validation computed intervals for these comparisons only for the
  full ranker: +0.0342 [+0.0251, +0.0428] vs item-CF and +0.0092 [+0.0039, +0.0146] vs the
  tower (`reports/ml-1m/validation_C.md`). The locked test plans both comparisons for the
  served variant.
- **Seed sensitivity:** a second tower seed differs from the first by −0.0044
  [−0.0105, +0.0017] nDCG@10. That is the same size as several of the differences above.
  The ranker was fit with one seed only.

## Locked test (window D, 1,326 viewers, evaluated once)

| System | nDCG@10 | Recall@100 | HitRate@10 | Coverage@10 | Long-tail@10 |
| --- | ---: | ---: | ---: | ---: | ---: |
| popularity | 0.0708 | 0.3207 | 0.287 | 0.040 | 0.000 |
| item-CF | 0.0680 | 0.2881 | 0.261 | 0.130 | 0.005 |
| two-tower | 0.0660 | 0.3169 | 0.273 | 0.275 | 0.133 |
| **tower → ranker_no_cf (served)** | **0.0744** | 0.3169 | 0.314 | 0.266 | 0.098 |

- **Primary (declared before D):** vs popularity +0.0037 [−0.0028, +0.0103]. Not
  distinguishable.
- **Measured gains:** vs the tower's order +0.0084 [+0.0034, +0.0139]; vs the hybrid
  +0.0148 [+0.0073, +0.0219].
- **Within noise:** vs item-CF +0.0064 [−0.0018, +0.0138].
- **D is a different population from C.** D covers December 2000 to February 2003, and
  its viewers mostly have long histories: 993 of 1,326 had 20+ prior likes, and only 189
  were cold. In C, 58% of viewers were cold. Absolute scores are lower on D for every
  system.
- **Recent history again showed no clear benefit** on the taste-shift slice (264 viewers):
  tower vs long-history tower −0.0074 [−0.0231, +0.0078]. Among stable viewers it helped
  the tower (+0.0121 [+0.0035, +0.0208]). That is one slice of several, so it is not a
  general claim.

## Known blind spots

- **Cold viewers:** 711 of the 1,223 viewers in window C (58%) had no prior ratings
  (MovieLens viewers rate in a burst at signup). Every system serves them the popularity list by design.
  Cold decisions are counted and reported separately, not ranked.
- **New titles:** a title with no rating in window A is outside the frozen catalog and can
  never be recommended (8 target ratings in C fell outside it). There is no content-only
  path for brand-new titles.
- **Popularity pull:** the tower leans toward popular titles (D39), so "More like X"
  explanations on ml-1m sometimes pair unrelated films. They are honest leave-one-out
  results, not curated reasons.
- **Ratings are not watching.** Bulk and same-second ratings make "next titles" a noisy
  stand-in for watch order. Ties are held out together, never split.
- **Taste shift:** the behavioural slice is small (110 viewers in C). There, recent history
  showed no measurable benefit: tower vs long-history tower −0.0085 [−0.0374, +0.0182]. No
  general claim is made.

## Selection bias and data limits

- **Who is in the data:** MovieLens 1M contains only viewers who rated at least 20 movies on
  a US research site around 2000–2003. Ratings are self-selected (people rate what they
  chose to watch), explicit, and on a 1–5 star scale.
- **Feedback loop:** the training data was shaped by the site's own recommender at the time,
  which this project cannot observe or correct for.
- **Demographics:** age, gender and occupation are present in the raw data but deliberately
  unused, and quality is not broken down by them. Nothing here supports a fairness claim.
- **Licence:** MovieLens data is not redistributed. Only aggregate metrics are published.

## Monitoring and fallback (demo service)

- **Fallbacks:** every feed carries its fallback reason (`no_likes`, `model_unavailable`,
  `timeout` or `model_error`), its model version and a trace ID.
- **Counters:** `/v1/metrics` counts fallbacks, empty and short slates, and excluded-title
  leaks, with no viewer identifiers.
- **Artifacts:** release verification and rollback are described in
  [operations.md](operations.md).
