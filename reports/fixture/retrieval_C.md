# Retrieval evaluation: fixture, window C (validation)

> **FIXTURE (synthetic) - pipeline check only, NOT a research result**

- Code `src-aa56ff0bea273d5c` · config `b043472127d85e5b` · seed 42 · locked test opened: **False**
- 184 positive-bearing decisions, the same for every system · catalog 239 · budget 100 · k = 10
- Retrieval: exact dot product over the full catalog, seen masked first
- Hardware: Apple M4, 10 cores, Python 3.12.13

## Two-tower training (window A only)

| Variant | Epochs (chosen on A holdout) | Holdout R@100 | Params | Train s | Peak RSS MB | Index bytes | Bundle |
|---|---:|---:|---:|---:|---:|---:|---|
| tower | 6 | 0.9244 | 51552 | 2.4 | 345.5 | 61184 | `181485bf5625` |
| tower_long_only | 4 | 0.9266 | 43360 | 1.5 | 345.5 | 61184 | `8b037a4da544` |
| tower_no_logq | 7 | 0.8690 | 51552 | 2.3 | 345.5 | 61184 | `a7a049c2c41f` |
| tower_seed43 | 3 | 0.9171 | 51552 | 1.4 | 345.5 | 61184 | `d38890108962` |

## Leaderboard

| System | Recall@100 | nDCG@10 | HitRate@10 | Coverage@10 | Diversity@10 | Long-tail@10 | Candidate miss | ms/decision |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| popularity | 0.8340 | 0.1801 | 0.5707 | 0.1674 | 0.7289 | 0.0022 | 0.0054 | 0.013 |
| content | 0.8359 | 0.1371 | 0.4837 | 0.8661 | 0.1909 | 0.6821 | 0.0272 | 0.024 |
| itemcf | 0.9246 | 0.3009 | 0.7500 | 0.4435 | 0.4758 | 0.2168 | 0.0054 | 0.060 |
| hybrid | 0.9238 | 0.2782 | 0.7065 | 0.4059 | 0.4139 | 0.1864 | 0.0109 | 0.146 |
| tower | 0.9098 | 0.2888 | 0.7174 | 0.5732 | 0.5602 | 0.2505 | 0.0109 | 0.091 |
| tower_long_only | 0.9155 | 0.2920 | 0.7174 | 0.4937 | 0.5577 | 0.2196 | 0.0054 | 0.066 |
| tower_no_logq | 0.8262 | 0.2033 | 0.5652 | 0.9665 | 0.4864 | 0.6413 | 0.0272 | 0.081 |
| tower_seed43 | 0.9163 | 0.3050 | 0.7228 | 0.5021 | 0.5548 | 0.1962 | 0.0054 | 0.079 |
| fused | 0.9208 | 0.2941 | 0.7446 | 0.4351 | 0.4375 | 0.1880 | 0.0109 | 0.244 |

## Paired bootstrap, nDCG@10 (viewers resampled, 95% CI)

| Baseline → Other | Baseline | Other | Abs. diff | 95% CI | Relative |
|---|---:|---:|---:|---|---:|
| popularity → tower | 0.1801 | 0.2888 | +0.1087 | [+0.0749, +0.1419] | +60.4% |
| itemcf → tower | 0.3009 | 0.2888 | -0.0121 | [-0.0333, +0.0095] | -4.0% |
| popularity → fused | 0.1801 | 0.2941 | +0.1140 | [+0.0775, +0.1504] | +63.3% |
| itemcf → fused | 0.3009 | 0.2941 | -0.0068 | [-0.0248, +0.0113] | -2.3% |
| tower → fused | 0.2888 | 0.2941 | +0.0053 | [-0.0130, +0.0241] | +1.8% |
| tower_long_only → tower | 0.2920 | 0.2888 | -0.0032 | [-0.0242, +0.0181] | -1.1% |
| tower_no_logq → tower | 0.2033 | 0.2888 | +0.0855 | [+0.0597, +0.1100] | +42.0% |
| tower → tower_seed43 | 0.2888 | 0.3050 | +0.0162 | [-0.0068, +0.0380] | +5.6% |

## Paired bootstrap, Recall@100 (candidate generation, 95% CI)

| Baseline → Other | Baseline | Other | Abs. diff | 95% CI |
|---|---:|---:|---:|---|
| popularity → tower | 0.8340 | 0.9098 | +0.0758 | [+0.0429, +0.1070] |
| itemcf → tower | 0.9246 | 0.9098 | -0.0148 | [-0.0337, +0.0050] |
| popularity → fused | 0.8340 | 0.9208 | +0.0868 | [+0.0542, +0.1176] |
| itemcf → fused | 0.9246 | 0.9208 | -0.0038 | [-0.0185, +0.0098] |
| tower → fused | 0.9098 | 0.9208 | +0.0110 | [-0.0036, +0.0260] |

## By viewers' prior likes (paired nDCG@10 difference)

| Slice | Baseline → Other | n | Abs. diff | 95% CI |
|---|---|---:|---:|---|
| 1-4 | popularity → tower | 135 | +0.1083 | [+0.0639, +0.1528] |
| 1-4 | itemcf → tower | 135 | -0.0075 | [-0.0335, +0.0177] |
| 1-4 | popularity → fused | 135 | +0.1081 | [+0.0639, +0.1517] |
| 5-19 | popularity → tower | 34 | +0.0925 | [+0.0420, +0.1393] |
| 5-19 | itemcf → tower | 34 | -0.0298 | [-0.0708, +0.0150] |
| 5-19 | popularity → fused | 34 | +0.0967 | [+0.0330, +0.1527] |
| 20+ | popularity → tower | 15 | +0.1499 | [+0.0652, +0.2424] |
| 20+ | itemcf → tower | 15 | -0.0128 | [-0.0796, +0.0709] |
| 20+ | popularity → fused | 15 | +0.2072 | [+0.1145, +0.2946] |

## Fused retrieval (RRF of tower, item-CF, genre, popularity)

- Mean candidate union before truncation: 158.79
- Mean final candidates carrying each source: {'tower': 87.42, 'itemcf': 89.7, 'content': 67.38, 'popularity': 71.89}

## Hard misses: two-tower (aggregate only)

- candidate_miss (no target in top 100): {'decisions': 2, 'mean_targets': 1.0, 'mean_target_popularity_percentile': 0.4017, 'mean_target_head_share': 0.5, 'by_prior_positives': {'1-4': 2}}
- candidate_hit: {'decisions': 182, 'mean_targets': 3.863, 'mean_target_popularity_percentile': 0.2388, 'mean_target_head_share': 0.5378, 'by_prior_positives': {'1-4': 133, '5-19': 34, '20+': 15}}
- hit@10 crosstab vs itemcf: {'both': 123, 'tower_only': 9, 'itemcf_only': 15, 'neither': 37}
- Popularity percentile 0 = most popular title. Aggregates only, no viewer data.

## Selection (window C only)

- Rule: highest nDCG@10 on C; fall back to the simplest system whose paired difference from the best has a 95% CI that includes zero
- Best on C: **itemcf** · Recommended: **itemcf**
- Reason: itemcf has the highest nDCG@10 on C
