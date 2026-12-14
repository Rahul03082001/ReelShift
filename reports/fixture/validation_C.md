# Validation (Milestone 3): fixture, window C

> **FIXTURE (synthetic) - pipeline check only, NOT a research result**

- Code `src-aa56ff0bea273d5c` · config `b043472127d85e5b` · seed 42 · locked test opened: **False**
- Hardware: Apple M4, 10 cores
- Candidate pool: two-tower top 100 (D39); rerankers only reorder it · budget 100 · k = 10
- Recall@100 invariance asserted for: tower, pool_popularity, pool_rrf, ranker, ranker_no_cf, tower_long_only, ranker_no_recent

## Raw counts (window C)

- window users: 191
- primary decisions: 187
- evaluable decisions: 184
- primary zero eligible targets: 3
- cold decisions: 136
- targets total: 705
- evaluable by prior positives: {'1-4': 135, '5-19': 34, '20+': 15}

## Rankers (fit on window B only)

| Ranker | Pool | Features | B decisions | All-identical-label groups | Fit / ES / refit groups | Rounds | B-ES nDCG@10 | Bundle |
|---|---|---|---:|---:|---|---:|---:|---|
| ranker | tower | all | 231 | 5 | 180 / 46 / 226 | 27 | 0.3423 | `1f6c3b7466e2` |
| ranker_no_cf | tower | no_cf | 231 | 5 | 180 / 46 / 226 | 40 | 0.3496 | `b1f30810acb8` |
| ranker_no_recent | tower_long_only | no_recent | 231 | 3 | 182 / 46 / 228 | 1 | 0.3419 | `79281d337c74` |

Main ranker feature gain (top 8): cf_rank 64.9, tower_rank 25.7, tower_score 17.3, cf_score 9.6, pop_rank 5.2, recent_genre_aff 5.1, log_pop 4.8, log_n_pos 4.5

## Leaderboard (n = 184, same decisions for every system)

| System | Recall@100 | nDCG@10 | HitRate@10 | Coverage@10 | Diversity@10 | Long-tail@10 | Candidate miss | Ranking miss | ms/decision |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| popularity | 0.8340 | 0.1801 | 0.5707 | 0.1674 | 0.7289 | 0.0022 | 0.0054 | 0.4239 | 0.01 |
| itemcf | 0.9246 | 0.3009 | 0.7500 | 0.4435 | 0.4758 | 0.2168 | 0.0054 | 0.2446 | 0.06 |
| tower | 0.9098 | 0.2888 | 0.7174 | 0.5732 | 0.5602 | 0.2505 | 0.0109 | 0.2717 | 0.09 |
| tower_long_only | 0.9155 | 0.2920 | 0.7174 | 0.4937 | 0.5577 | 0.2196 | 0.0054 | 0.2772 | 0.07 |
| pool_popularity | 0.9098 | 0.1812 | 0.5815 | 0.1715 | 0.7300 | 0.0022 | 0.0109 | 0.4076 | 0.27 |
| pool_rrf | 0.9098 | 0.2941 | 0.7446 | 0.4351 | 0.4375 | 0.1880 | 0.0109 | 0.2446 | 0.27 |
| ranker | 0.9098 | 0.3025 | 0.7337 | 0.4686 | 0.5144 | 0.1641 | 0.0109 | 0.2554 | 0.46 |
| ranker_no_cf | 0.9098 | 0.3044 | 0.7283 | 0.4686 | 0.5591 | 0.1310 | 0.0109 | 0.2609 | 0.56 |
| ranker_no_recent | 0.9155 | 0.2897 | 0.7065 | 0.5439 | 0.5501 | 0.1647 | 0.0054 | 0.2880 | 0.28 |

## Paired bootstrap, nDCG@10 (viewers resampled, 95% CI)

| Baseline → Other | Baseline | Other | Abs. diff | 95% CI | Relative |
|---|---:|---:|---:|---|---:|
| popularity → ranker | 0.1801 | 0.3025 | +0.1225 | [+0.0891, +0.1531] | +68.0% |
| tower → ranker | 0.2888 | 0.3025 | +0.0137 | [-0.0032, +0.0309] | +4.8% |
| pool_rrf → ranker | 0.2941 | 0.3025 | +0.0085 | [-0.0082, +0.0259] | +2.9% |
| pool_popularity → ranker | 0.1812 | 0.3025 | +0.1213 | [+0.0883, +0.1518] | +66.9% |
| itemcf → ranker | 0.3009 | 0.3025 | +0.0017 | [-0.0176, +0.0203] | +0.6% |
| popularity → pool_popularity | 0.1801 | 0.1812 | +0.0012 | [-0.0006, +0.0035] | +0.7% |
| tower → pool_rrf | 0.2888 | 0.2941 | +0.0053 | [-0.0130, +0.0241] | +1.8% |
| popularity → ranker_no_cf | 0.1801 | 0.3044 | +0.1244 | [+0.0910, +0.1565] | +69.1% |
| popularity → ranker_no_recent | 0.1801 | 0.2897 | +0.1096 | [+0.0791, +0.1432] | +60.9% |
| ranker_no_cf → ranker | 0.3044 | 0.3025 | -0.0019 | [-0.0167, +0.0121] | -0.6% |
| ranker_no_recent → ranker | 0.2897 | 0.3025 | +0.0128 | [-0.0058, +0.0316] | +4.4% |
| ranker_no_cf → ranker_no_recent | 0.3044 | 0.2897 | -0.0147 | [-0.0366, +0.0078] | -4.8% |
| tower_long_only → tower | 0.2920 | 0.2888 | -0.0032 | [-0.0242, +0.0181] | -1.1% |

## By viewers' prior likes (paired nDCG@10 difference)

| Slice | Baseline → Other | n | Abs. diff | 95% CI |
|---|---|---:|---:|---|
| 1-4 | popularity → ranker | 135 | +0.1254 | [+0.0867, +0.1671] |
| 1-4 | popularity → ranker_no_cf | 135 | +0.1212 | [+0.0805, +0.1640] |
| 1-4 | tower → ranker | 135 | +0.0171 | [-0.0032, +0.0368] |
| 5-19 | popularity → ranker | 34 | +0.0959 | [+0.0384, +0.1542] |
| 5-19 | popularity → ranker_no_cf | 34 | +0.0980 | [+0.0384, +0.1540] |
| 5-19 | tower → ranker | 34 | +0.0035 | [-0.0257, +0.0328] |
| 20+ | popularity → ranker | 15 | +0.1568 | [+0.0770, +0.2432] |
| 20+ | popularity → ranker_no_cf | 15 | +0.2127 | [+0.0876, +0.3319] |
| 20+ | tower → ranker | 15 | +0.0069 | [-0.0511, +0.0631] |

## Taste-shift slice (behavioural proxy; threshold set on B, frozen)

- Rule: >= 10 positives; TVD of genre mix, last 5 vs older positives; threshold = B quantile, frozen
- Threshold from B: 0.436111

| Slice | n | popularity | tower_long_only | tower | ranker_no_recent | ranker |
|---|---:|---:|---:|---:|---:|---:|
| shift | 6 | 0.0000 | 0.1254 | 0.2006 | 0.0229 | 0.1675 |
| stable | 18 | 0.1361 | 0.2252 | 0.2457 | 0.1852 | 0.2628 |
| undefined (<10 positives) | 160 | 0.1917 | 0.3057 | 0.2970 | 0.3115 | 0.3121 |

| Slice | Baseline → Other | n | Abs. diff | 95% CI |
|---|---|---:|---:|---|
| shift | tower_long_only → tower | 6 | +0.0752 | [-0.0093, +0.1782] |
| shift | ranker_no_recent → ranker | 6 | +0.1446 | [+0.0308, +0.2736] |
| shift | popularity → ranker | 6 | +0.1675 | [+0.0493, +0.2965] |
| stable | tower_long_only → tower | 18 | +0.0205 | [-0.0414, +0.0810] |
| stable | ranker_no_recent → ranker | 18 | +0.0776 | [-0.0046, +0.1893] |
| stable | popularity → ranker | 18 | +0.1267 | [+0.0623, +0.1945] |
| undefined (<10 positives) | tower_long_only → tower | 160 | -0.0088 | [-0.0320, +0.0136] |
| undefined (<10 positives) | ranker_no_recent → ranker | 160 | +0.0006 | [-0.0166, +0.0175] |
| undefined (<10 positives) | popularity → ranker | 160 | +0.1203 | [+0.0840, +0.1578] |

## One win and one loss vs popularity (aggregate only)

- wins (only ranker hits@10): {'decisions': 40, 'by_prior_positives': {'1-4': 23, '5-19': 10, '20+': 7}, 'mean_targets': 3.35, 'mean_target_popularity_percentile': 0.2844, 'mean_target_head_share': 0.4598}
- losses (only popularity hits@10): {'decisions': 10, 'by_prior_positives': {'1-4': 10}, 'mean_targets': 4.3, 'mean_target_popularity_percentile': 0.2234, 'mean_target_head_share': 0.6017}
- note: Aggregates only. Popularity percentile 0 = most popular title.

## Selection (window C only)

- Rule: highest nDCG@10 on C; fall back to the simplest system whose paired difference from the best has a 95% CI that includes zero
- Simplicity order: popularity, itemcf, tower_long_only, tower, pool_popularity, pool_rrf, ranker_no_cf, ranker_no_recent, ranker
- Best on C: **ranker_no_cf** · Recommended: **itemcf**
- Reason: ranker_no_cf is best on C but its nDCG@10 gain over the simpler itemcf (+0.0035, 95% CI [-0.0176, +0.0247]) includes zero, so the simpler system is preferred
- Caveat: itemcf vs popularity, nDCG@10 +0.1208 (95% CI [+0.0866, +0.1561]). The rule compares each simpler system with the best one only, so this is reported separately.
