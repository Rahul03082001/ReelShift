# Locked test: ml-1m, window D

> **MovieLens 1M - LOCKED TEST window D (offline, predictive; evaluated once)**

- Opened 2026-12-14T01:08:53+00:00 (attempt 1); frozen 2026-12-13T22:45:05+00:00, manifest `c8f4559f4a8ed535`
- Code `src-aa56ff0bea273d5c` · config `b043472127d85e5b` · seed 42
- Champion (chosen on window C, before D): **ranker_no_cf**
- Hardware: Apple M4, 10 cores

## Primary comparison (declared before D was opened)

nDCG@10, ranker_no_cf vs popularity on 1326 viewers: 0.0744 vs 0.0708, difference **+0.0037** (95% CI [-0.0028, +0.0103], relative +5.2%).

## Raw counts (window D)

- window users: 1367
- primary decisions: 1367
- evaluable decisions: 1326
- primary zero eligible targets: 41
- cold decisions: 189
- targets total: 6694
- evaluable by prior positives: {'1-4': 226, '5-19': 107, '20+': 993}
- cold evaluable: 188

## Every system (n = 1326, same decisions)

| System | Recall@100 | nDCG@10 | HitRate@10 | Coverage@10 | Diversity@10 | Long-tail@10 | Candidate miss | Ranking miss |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| popularity | 0.3207 | 0.0708 | 0.2866 | 0.0403 | 0.6857 | 0.0000 | 0.3100 | 0.4035 |
| content | 0.0909 | 0.0194 | 0.0890 | 0.3077 | 0.0780 | 0.2918 | 0.7066 | 0.2044 |
| itemcf | 0.2881 | 0.0680 | 0.2609 | 0.1301 | 0.6594 | 0.0052 | 0.3816 | 0.3575 |
| hybrid | 0.2914 | 0.0597 | 0.2700 | 0.0973 | 0.5926 | 0.0014 | 0.3462 | 0.3839 |
| tower_long_only | 0.3127 | 0.0599 | 0.2647 | 0.2453 | 0.5783 | 0.1154 | 0.3348 | 0.4005 |
| tower | 0.3169 | 0.0660 | 0.2730 | 0.2750 | 0.5742 | 0.1331 | 0.3288 | 0.3982 |
| fused | 0.3280 | 0.0732 | 0.3122 | 0.1200 | 0.6213 | 0.0029 | 0.3017 | 0.3861 |
| pool_popularity | 0.3169 | 0.0753 | 0.3024 | 0.0931 | 0.6834 | 0.0000 | 0.3288 | 0.3688 |
| pool_rrf | 0.3169 | 0.0737 | 0.3167 | 0.1485 | 0.6247 | 0.0084 | 0.3288 | 0.3544 |
| ranker_no_cf (champion) | 0.3169 | 0.0744 | 0.3137 | 0.2657 | 0.6179 | 0.0977 | 0.3288 | 0.3575 |
| ranker_no_recent | 0.3127 | 0.0713 | 0.3032 | 0.1572 | 0.6653 | 0.0398 | 0.3348 | 0.3620 |
| ranker | 0.3169 | 0.0741 | 0.3009 | 0.2316 | 0.6421 | 0.0645 | 0.3288 | 0.3703 |

## Planned paired comparisons, nDCG@10 (viewers resampled, 95% CI)

| Baseline → Other | Baseline | Other | Abs. diff | 95% CI | Relative |
|---|---:|---:|---:|---|---:|
| popularity → ranker_no_cf | 0.0708 | 0.0744 | +0.0037 | [-0.0028, +0.0103] | +5.2% |
| itemcf → ranker_no_cf | 0.0680 | 0.0744 | +0.0064 | [-0.0018, +0.0138] | +9.5% |
| tower → ranker_no_cf | 0.0660 | 0.0744 | +0.0084 | [+0.0034, +0.0139] | +12.8% |
| fused → ranker_no_cf | 0.0732 | 0.0744 | +0.0013 | [-0.0051, +0.0078] | +1.7% |
| hybrid → ranker_no_cf | 0.0597 | 0.0744 | +0.0148 | [+0.0073, +0.0219] | +24.7% |
| ranker_no_cf → ranker | 0.0744 | 0.0741 | -0.0003 | [-0.0040, +0.0031] | -0.4% |
| ranker_no_recent → ranker | 0.0713 | 0.0741 | +0.0028 | [-0.0036, +0.0086] | +3.9% |
| tower_long_only → tower | 0.0599 | 0.0660 | +0.0061 | [-0.0006, +0.0125] | +10.2% |
| popularity → itemcf | 0.0708 | 0.0680 | -0.0028 | [-0.0100, +0.0046] | -3.9% |
| popularity → tower | 0.0708 | 0.0660 | -0.0048 | [-0.0129, +0.0034] | -6.7% |

## By viewers' prior likes

| Slice | Baseline → Other | n | Abs. diff | 95% CI |
|---|---|---:|---:|---|
| 1-4 | popularity → ranker_no_cf | 226 | +0.0059 | [-0.0085, +0.0207] |
| 1-4 | itemcf → ranker_no_cf | 226 | +0.0420 | [+0.0171, +0.0671] |
| 1-4 | tower → ranker_no_cf | 226 | -0.0075 | [-0.0218, +0.0057] |
| 5-19 | popularity → ranker_no_cf | 107 | +0.0272 | [+0.0053, +0.0505] |
| 5-19 | itemcf → ranker_no_cf | 107 | +0.0195 | [-0.0093, +0.0483] |
| 5-19 | tower → ranker_no_cf | 107 | +0.0199 | [+0.0009, +0.0385] |
| 20+ | popularity → ranker_no_cf | 993 | +0.0006 | [-0.0077, +0.0089] |
| 20+ | itemcf → ranker_no_cf | 993 | -0.0031 | [-0.0118, +0.0058] |
| 20+ | tower → ranker_no_cf | 993 | +0.0108 | [+0.0049, +0.0174] |

## Taste-shift slice (threshold from B, frozen)

| Slice | n | popularity | tower_long_only | tower | ranker_no_recent | ranker |
|---|---:|---:|---:|---:|---:|---:|
| shift | 264 | 0.0534 | 0.0393 | 0.0319 | 0.0526 | 0.0472 |
| stable | 793 | 0.0561 | 0.0387 | 0.0508 | 0.0538 | 0.0581 |
| undefined (<10 positives) | 269 | 0.1310 | 0.1426 | 0.1444 | 0.1415 | 0.1477 |

## Failure analysis (aggregate only)

- popularity: candidate miss 0.3100, ranking miss 0.4035
- itemcf: candidate miss 0.3816, ranking miss 0.3575
- tower: candidate miss 0.3288, ranking miss 0.3982
- ranker_no_cf: candidate miss 0.3288, ranking miss 0.3575
- wins (only ranker_no_cf hits@10): {'decisions': 138, 'by_prior_positives': {'1-4': 33, '5-19': 15, '20+': 90}, 'mean_targets': 5.543, 'mean_target_popularity_percentile': 0.1593, 'mean_target_head_share': 0.717}
- losses (only popularity hits@10): {'decisions': 102, 'by_prior_positives': {'1-4': 23, '5-19': 1, '20+': 78}, 'mean_targets': 6.088, 'mean_target_popularity_percentile': 0.106, 'mean_target_head_share': 0.8236}
- note: Aggregates only. Popularity percentile 0 = most popular title.

No model, threshold or weight was changed after this window was opened.
