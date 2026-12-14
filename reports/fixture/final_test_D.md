# Locked test: fixture, window D

> **FIXTURE (synthetic) - protocol check only, NOT a research result**

- Opened 2026-12-13T22:45:00+00:00 (attempt 1); frozen 2026-12-13T22:44:59+00:00, manifest `895ed83257911079`
- Code `src-aa56ff0bea273d5c` · config `b043472127d85e5b` · seed 42
- Champion (chosen on window C, before D): **itemcf**
- Hardware: Apple M4, 10 cores

## Primary comparison (declared before D was opened)

nDCG@10, itemcf vs popularity on 150 viewers: 0.3336 vs 0.2024, difference **+0.1311** (95% CI [+0.0882, +0.1717], relative +64.8%).

## Raw counts (window D)

- window users: 153
- primary decisions: 153
- evaluable decisions: 150
- primary zero eligible targets: 3
- cold decisions: 114
- targets total: 596
- evaluable by prior positives: {'1-4': 115, '5-19': 25, '20+': 10}
- cold evaluable: 114

## Every system (n = 150, same decisions)

| System | Recall@100 | nDCG@10 | HitRate@10 | Coverage@10 | Diversity@10 | Long-tail@10 | Candidate miss | Ranking miss |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| popularity | 0.8010 | 0.2024 | 0.6333 | 0.1715 | 0.7202 | 0.0047 | 0.0267 | 0.3400 |
| content | 0.8834 | 0.1557 | 0.5467 | 0.8996 | 0.2028 | 0.7067 | 0.0133 | 0.4400 |
| itemcf (champion) | 0.9162 | 0.3336 | 0.8333 | 0.4561 | 0.4690 | 0.2593 | 0.0133 | 0.1533 |
| hybrid | 0.9298 | 0.3020 | 0.7933 | 0.4017 | 0.4182 | 0.2020 | 0.0067 | 0.2000 |
| tower_long_only | 0.9366 | 0.3490 | 0.9067 | 0.5021 | 0.5635 | 0.2573 | 0.0000 | 0.0933 |
| tower | 0.9271 | 0.3248 | 0.8333 | 0.5732 | 0.5643 | 0.2713 | 0.0067 | 0.1600 |
| fused | 0.9266 | 0.3327 | 0.8200 | 0.4351 | 0.4340 | 0.2100 | 0.0133 | 0.1667 |
| pool_popularity | 0.9271 | 0.2031 | 0.6333 | 0.1757 | 0.7221 | 0.0047 | 0.0067 | 0.3600 |
| pool_rrf | 0.9271 | 0.3327 | 0.8200 | 0.4351 | 0.4340 | 0.2100 | 0.0067 | 0.1733 |
| ranker_no_cf | 0.9271 | 0.3304 | 0.8333 | 0.4644 | 0.5638 | 0.1553 | 0.0067 | 0.1600 |
| ranker_no_recent | 0.9366 | 0.3314 | 0.8333 | 0.5356 | 0.5547 | 0.1907 | 0.0000 | 0.1667 |
| ranker | 0.9271 | 0.3285 | 0.8200 | 0.4686 | 0.5347 | 0.1853 | 0.0067 | 0.1733 |

## Planned paired comparisons, nDCG@10 (viewers resampled, 95% CI)

| Baseline → Other | Baseline | Other | Abs. diff | 95% CI | Relative |
|---|---:|---:|---:|---|---:|
| popularity → itemcf | 0.2024 | 0.3336 | +0.1311 | [+0.0882, +0.1717] | +64.8% |
| tower → itemcf | 0.3248 | 0.3336 | +0.0088 | [-0.0172, +0.0355] | +2.7% |
| fused → itemcf | 0.3327 | 0.3336 | +0.0008 | [-0.0208, +0.0222] | +0.3% |
| hybrid → itemcf | 0.3020 | 0.3336 | +0.0316 | [+0.0099, +0.0557] | +10.5% |
| ranker_no_cf → ranker | 0.3304 | 0.3285 | -0.0019 | [-0.0166, +0.0127] | -0.6% |
| ranker_no_recent → ranker | 0.3314 | 0.3285 | -0.0030 | [-0.0243, +0.0182] | -0.9% |
| tower_long_only → tower | 0.3490 | 0.3248 | -0.0242 | [-0.0491, -0.0017] | -6.9% |
| popularity → tower | 0.2024 | 0.3248 | +0.1224 | [+0.0811, +0.1618] | +60.4% |

## By viewers' prior likes

| Slice | Baseline → Other | n | Abs. diff | 95% CI |
|---|---|---:|---:|---|
| 1-4 | popularity → itemcf | 115 | +0.1209 | [+0.0718, +0.1717] |
| 1-4 | tower → itemcf | 115 | +0.0007 | [-0.0300, +0.0314] |
| 1-4 | fused → itemcf | 115 | +0.0004 | [-0.0258, +0.0275] |
| 5-19 | popularity → itemcf | 25 | +0.1932 | [+0.1132, +0.2843] |
| 5-19 | tower → itemcf | 25 | +0.0453 | [-0.0184, +0.0992] |
| 5-19 | fused → itemcf | 25 | +0.0095 | [-0.0350, +0.0504] |
| 20+ | popularity → itemcf | 10 | +0.0943 | [+0.0264, +0.1736] |
| 20+ | tower → itemcf | 10 | +0.0104 | [-0.1278, +0.1409] |
| 20+ | fused → itemcf | 10 | -0.0153 | [-0.0321, +0.0000] |

## Taste-shift slice (threshold from B, frozen)

| Slice | n | popularity | tower_long_only | tower | ranker_no_recent | ranker |
|---|---:|---:|---:|---:|---:|---:|
| shift | 8 | 0.1071 | 0.2578 | 0.2065 | 0.2914 | 0.2691 |
| stable | 13 | 0.0090 | 0.2240 | 0.1791 | 0.1211 | 0.2245 |
| undefined (<10 positives) | 129 | 0.2278 | 0.3673 | 0.3468 | 0.3551 | 0.3426 |

## Failure analysis (aggregate only)

- popularity: candidate miss 0.0267, ranking miss 0.3400
- itemcf: candidate miss 0.0133, ranking miss 0.1533
- tower: candidate miss 0.0067, ranking miss 0.1600
- wins (only itemcf hits@10): {'decisions': 38, 'by_prior_positives': {'1-4': 23, '5-19': 12, '20+': 3}, 'mean_targets': 3.395, 'mean_target_popularity_percentile': 0.3096, 'mean_target_head_share': 0.4599}
- losses (only popularity hits@10): {'decisions': 8, 'by_prior_positives': {'1-4': 8}, 'mean_targets': 4.25, 'mean_target_popularity_percentile': 0.2175, 'mean_target_head_share': 0.6792}
- note: Aggregates only. Popularity percentile 0 = most popular title.

No model, threshold or weight was changed after this window was opened.
