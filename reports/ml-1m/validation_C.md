# Validation (Milestone 3): ml-1m, window C

> **MovieLens 1M - validation window C (offline, predictive)**

- Code `src-aa56ff0bea273d5c` · config `b043472127d85e5b` · seed 42 · locked test opened: **False**
- Hardware: Apple M4, 10 cores
- Candidate pool: two-tower top 100 (D39); rerankers only reorder it · budget 100 · k = 10
- Recall@100 invariance asserted for: tower, pool_popularity, pool_rrf, ranker, ranker_no_cf, tower_long_only, ranker_no_recent

## Raw counts (window C)

- window users: 1223
- primary decisions: 1219
- evaluable decisions: 1174
- primary zero eligible targets: 45
- cold decisions: 711
- targets total: 7763
- evaluable by prior positives: {'1-4': 710, '5-19': 57, '20+': 407}

## Rankers (fit on window B only)

| Ranker | Pool | Features | B decisions | All-identical-label groups | Fit / ES / refit groups | Rounds | B-ES nDCG@10 | Bundle |
|---|---|---|---:|---:|---|---:|---:|---|
| ranker | tower | all | 1206 | 117 | 879 / 210 / 1089 | 17 | 0.2137 | `fcb94399217e` |
| ranker_no_cf | tower | no_cf | 1206 | 117 | 879 / 210 / 1089 | 41 | 0.2201 | `a0046f13c5be` |
| ranker_no_recent | tower_long_only | no_recent | 1206 | 115 | 876 / 215 / 1091 | 24 | 0.2066 | `7045b7aa2db1` |

Main ranker feature gain (top 8): pop_rank 65.3, log_pop 52.6, tower_rank 48.6, tower_score 19.5, log_n_rated 13.7, cf_rank 9.2, content_score 8.8, cf_score 8.2

## Leaderboard (n = 1174, same decisions for every system)

| System | Recall@100 | nDCG@10 | HitRate@10 | Coverage@10 | Diversity@10 | Long-tail@10 | Candidate miss | Ranking miss | ms/decision |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| popularity | 0.3692 | 0.1025 | 0.4182 | 0.0341 | 0.6784 | 0.0000 | 0.2053 | 0.3765 | 0.11 |
| itemcf | 0.3195 | 0.0734 | 0.3194 | 0.1787 | 0.6003 | 0.0174 | 0.2632 | 0.4174 | 0.18 |
| tower | 0.3967 | 0.0984 | 0.4353 | 0.2285 | 0.6026 | 0.1013 | 0.1985 | 0.3663 | 0.34 |
| tower_long_only | 0.3988 | 0.0942 | 0.4344 | 0.1969 | 0.5981 | 0.0875 | 0.1934 | 0.3722 | 0.32 |
| pool_popularity | 0.3967 | 0.1008 | 0.4174 | 0.0730 | 0.6800 | 0.0000 | 0.1985 | 0.3842 | 0.91 |
| pool_rrf | 0.3967 | 0.0912 | 0.4114 | 0.1228 | 0.5973 | 0.0047 | 0.1985 | 0.3901 | 0.91 |
| ranker | 0.3967 | 0.1075 | 0.4591 | 0.1807 | 0.6388 | 0.0660 | 0.1985 | 0.3424 | 1.04 |
| ranker_no_cf | 0.3967 | 0.1052 | 0.4557 | 0.2148 | 0.6332 | 0.0979 | 0.1985 | 0.3458 | 1.19 |
| ranker_no_recent | 0.3988 | 0.1090 | 0.4642 | 0.1172 | 0.6417 | 0.0544 | 0.1934 | 0.3424 | 1.08 |

## Paired bootstrap, nDCG@10 (viewers resampled, 95% CI)

| Baseline → Other | Baseline | Other | Abs. diff | 95% CI | Relative |
|---|---:|---:|---:|---|---:|
| popularity → ranker | 0.1025 | 0.1075 | +0.0051 | [-0.0017, +0.0117] | +4.9% |
| tower → ranker | 0.0984 | 0.1075 | +0.0092 | [+0.0039, +0.0146] | +9.3% |
| pool_rrf → ranker | 0.0912 | 0.1075 | +0.0164 | [+0.0098, +0.0233] | +18.0% |
| pool_popularity → ranker | 0.1008 | 0.1075 | +0.0067 | [+0.0005, +0.0130] | +6.7% |
| itemcf → ranker | 0.0734 | 0.1075 | +0.0342 | [+0.0251, +0.0428] | +46.5% |
| popularity → pool_popularity | 0.1025 | 0.1008 | -0.0017 | [-0.0043, +0.0012] | -1.6% |
| tower → pool_rrf | 0.0984 | 0.0912 | -0.0072 | [-0.0144, +0.0001] | -7.3% |
| popularity → ranker_no_cf | 0.1025 | 0.1052 | +0.0027 | [-0.0040, +0.0094] | +2.7% |
| popularity → ranker_no_recent | 0.1025 | 0.1090 | +0.0065 | [+0.0002, +0.0129] | +6.4% |
| ranker_no_cf → ranker | 0.1052 | 0.1075 | +0.0023 | [-0.0009, +0.0057] | +2.2% |
| ranker_no_recent → ranker | 0.1090 | 0.1075 | -0.0015 | [-0.0064, +0.0038] | -1.4% |
| ranker_no_cf → ranker_no_recent | 0.1052 | 0.1090 | +0.0038 | [-0.0017, +0.0091] | +3.6% |
| tower_long_only → tower | 0.0942 | 0.0984 | +0.0041 | [-0.0026, +0.0111] | +4.4% |

## By viewers' prior likes (paired nDCG@10 difference)

| Slice | Baseline → Other | n | Abs. diff | 95% CI |
|---|---|---:|---:|---|
| 1-4 | popularity → ranker | 710 | +0.0122 | [+0.0046, +0.0201] |
| 1-4 | popularity → ranker_no_cf | 710 | +0.0095 | [+0.0020, +0.0172] |
| 1-4 | tower → ranker | 710 | +0.0121 | [+0.0052, +0.0187] |
| 5-19 | popularity → ranker | 57 | -0.0035 | [-0.0446, +0.0378] |
| 5-19 | popularity → ranker_no_cf | 57 | -0.0037 | [-0.0420, +0.0347] |
| 5-19 | tower → ranker | 57 | +0.0044 | [-0.0177, +0.0269] |
| 20+ | popularity → ranker | 407 | -0.0061 | [-0.0187, +0.0048] |
| 20+ | popularity → ranker_no_cf | 407 | -0.0082 | [-0.0208, +0.0027] |
| 20+ | tower → ranker | 407 | +0.0048 | [-0.0038, +0.0138] |

## Taste-shift slice (behavioural proxy; threshold set on B, frozen)

- Rule: >= 10 positives; TVD of genre mix, last 5 vs older positives; threshold = B quantile, frozen
- Threshold from B: 0.578182

| Slice | n | popularity | tower_long_only | tower | ranker_no_recent | ranker |
|---|---:|---:|---:|---:|---:|---:|
| shift | 110 | 0.0445 | 0.0527 | 0.0442 | 0.0429 | 0.0388 |
| stable | 327 | 0.0563 | 0.0410 | 0.0441 | 0.0552 | 0.0527 |
| undefined (<10 positives) | 737 | 0.1316 | 0.1241 | 0.1305 | 0.1428 | 0.1421 |

| Slice | Baseline → Other | n | Abs. diff | 95% CI |
|---|---|---:|---:|---|
| shift | tower_long_only → tower | 110 | -0.0085 | [-0.0374, +0.0182] |
| shift | ranker_no_recent → ranker | 110 | -0.0041 | [-0.0304, +0.0182] |
| shift | popularity → ranker | 110 | -0.0057 | [-0.0275, +0.0136] |
| stable | tower_long_only → tower | 327 | +0.0031 | [-0.0101, +0.0155] |
| stable | ranker_no_recent → ranker | 327 | -0.0025 | [-0.0153, +0.0105] |
| stable | popularity → ranker | 327 | -0.0035 | [-0.0180, +0.0109] |
| undefined (<10 positives) | tower_long_only → tower | 737 | +0.0065 | [-0.0016, +0.0142] |
| undefined (<10 positives) | ranker_no_recent → ranker | 737 | -0.0006 | [-0.0064, +0.0047] |
| undefined (<10 positives) | popularity → ranker | 737 | +0.0105 | [+0.0034, +0.0178] |

## One win and one loss vs popularity (aggregate only)

- wins (only ranker hits@10): {'decisions': 131, 'by_prior_positives': {'1-4': 92, '5-19': 6, '20+': 33}, 'mean_targets': 6.336, 'mean_target_popularity_percentile': 0.1694, 'mean_target_head_share': 0.6919}
- losses (only popularity hits@10): {'decisions': 83, 'by_prior_positives': {'1-4': 41, '5-19': 5, '20+': 37}, 'mean_targets': 7.964, 'mean_target_popularity_percentile': 0.0989, 'mean_target_head_share': 0.8449}
- note: Aggregates only. Popularity percentile 0 = most popular title.

## Selection (window C only)

- Rule: highest nDCG@10 on C; fall back to the simplest system whose paired difference from the best has a 95% CI that includes zero
- Simplicity order: popularity, itemcf, tower_long_only, tower, pool_popularity, pool_rrf, ranker_no_cf, ranker_no_recent, ranker
- Best on C: **ranker_no_recent** · Recommended: **ranker_no_cf**
- Reason: ranker_no_recent is best on C but its nDCG@10 gain over the simpler ranker_no_cf (+0.0038, 95% CI [-0.0017, +0.0091]) includes zero, so the simpler system is preferred
- Caveat: ranker_no_cf vs popularity, nDCG@10 +0.0027 (95% CI [-0.0040, +0.0094]). The rule compares each simpler system with the best one only, so this is reported separately.
