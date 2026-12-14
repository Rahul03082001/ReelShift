# Retrieval evaluation: ml-1m, window C (validation)

> **MovieLens 1M - validation window C (offline, predictive)**

- Code `src-aa56ff0bea273d5c` · config `b043472127d85e5b` · seed 42 · locked test opened: **False**
- 1174 positive-bearing decisions, the same for every system · catalog 3575 · budget 100 · k = 10
- Retrieval: exact dot product over the full catalog, seen masked first
- Hardware: Apple M4, 10 cores, Python 3.12.13

## Two-tower training (window A only)

| Variant | Epochs (chosen on A holdout) | Holdout R@100 | Params | Train s | Peak RSS MB | Index bytes | Bundle |
|---|---:|---:|---:|---:|---:|---:|---|
| tower | 8 | 0.5873 | 158944 | 99.2 | 466.9 | 915200 | `6dfbaba19e77` |
| tower_long_only | 8 | 0.4845 | 150752 | 95.8 | 466.9 | 915200 | `a9905d421121` |
| tower_no_logq | 8 | 0.3949 | 158944 | 101.1 | 466.9 | 915200 | `f1c587b0e045` |
| tower_seed43 | 7 | 0.5872 | 158944 | 109.4 | 466.9 | 915200 | `d0d1c7343325` |

## Leaderboard

| System | Recall@100 | nDCG@10 | HitRate@10 | Coverage@10 | Diversity@10 | Long-tail@10 | Candidate miss | ms/decision |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| popularity | 0.3692 | 0.1025 | 0.4182 | 0.0341 | 0.6784 | 0.0000 | 0.2053 | 0.116 |
| content | 0.0875 | 0.0232 | 0.1184 | 0.3194 | 0.0949 | 0.2545 | 0.6678 | 0.220 |
| itemcf | 0.3195 | 0.0734 | 0.3194 | 0.1787 | 0.6003 | 0.0174 | 0.2632 | 0.185 |
| hybrid | 0.3322 | 0.0738 | 0.3586 | 0.1206 | 0.5317 | 0.0072 | 0.2342 | 0.555 |
| tower | 0.3967 | 0.0984 | 0.4353 | 0.2285 | 0.6026 | 0.1013 | 0.1985 | 0.362 |
| tower_long_only | 0.3988 | 0.0942 | 0.4344 | 0.1969 | 0.5981 | 0.0875 | 0.1934 | 0.323 |
| tower_no_logq | 0.2004 | 0.0374 | 0.1831 | 0.5547 | 0.5323 | 0.7158 | 0.4148 | 0.347 |
| tower_seed43 | 0.3989 | 0.0940 | 0.4302 | 0.2327 | 0.6093 | 0.0825 | 0.1874 | 0.336 |
| fused | 0.3873 | 0.0916 | 0.4174 | 0.1049 | 0.5903 | 0.0034 | 0.1848 | 0.925 |

## Paired bootstrap, nDCG@10 (viewers resampled, 95% CI)

| Baseline → Other | Baseline | Other | Abs. diff | 95% CI | Relative |
|---|---:|---:|---:|---|---:|
| popularity → tower | 0.1025 | 0.0984 | -0.0041 | [-0.0128, +0.0041] | -4.0% |
| itemcf → tower | 0.0734 | 0.0984 | +0.0250 | [+0.0158, +0.0340] | +34.0% |
| popularity → fused | 0.1025 | 0.0916 | -0.0108 | [-0.0182, -0.0036] | -10.6% |
| itemcf → fused | 0.0734 | 0.0916 | +0.0183 | [+0.0115, +0.0251] | +24.9% |
| tower → fused | 0.0984 | 0.0916 | -0.0067 | [-0.0140, +0.0008] | -6.8% |
| tower_long_only → tower | 0.0942 | 0.0984 | +0.0041 | [-0.0026, +0.0111] | +4.4% |
| tower_no_logq → tower | 0.0374 | 0.0984 | +0.0609 | [+0.0527, +0.0691] | +162.8% |
| tower → tower_seed43 | 0.0984 | 0.0940 | -0.0044 | [-0.0105, +0.0017] | -4.5% |

## Paired bootstrap, Recall@100 (candidate generation, 95% CI)

| Baseline → Other | Baseline | Other | Abs. diff | 95% CI |
|---|---:|---:|---:|---|
| popularity → tower | 0.3692 | 0.3967 | +0.0275 | [+0.0104, +0.0450] |
| itemcf → tower | 0.3195 | 0.3967 | +0.0771 | [+0.0589, +0.0968] |
| popularity → fused | 0.3692 | 0.3873 | +0.0182 | [+0.0083, +0.0281] |
| itemcf → fused | 0.3195 | 0.3873 | +0.0678 | [+0.0563, +0.0790] |
| tower → fused | 0.3967 | 0.3873 | -0.0093 | [-0.0234, +0.0040] |

## By viewers' prior likes (paired nDCG@10 difference)

| Slice | Baseline → Other | n | Abs. diff | 95% CI |
|---|---|---:|---:|---|
| 1-4 | popularity → tower | 710 | +0.0001 | [-0.0098, +0.0103] |
| 1-4 | itemcf → tower | 710 | +0.0481 | [+0.0364, +0.0603] |
| 1-4 | popularity → fused | 710 | -0.0194 | [-0.0295, -0.0097] |
| 5-19 | popularity → tower | 57 | -0.0080 | [-0.0513, +0.0367] |
| 5-19 | itemcf → tower | 57 | +0.0137 | [-0.0230, +0.0500] |
| 5-19 | popularity → fused | 57 | -0.0070 | [-0.0407, +0.0271] |
| 20+ | popularity → tower | 407 | -0.0109 | [-0.0250, +0.0025] |
| 20+ | itemcf → tower | 407 | -0.0138 | [-0.0280, -0.0004] |
| 20+ | popularity → fused | 407 | +0.0035 | [-0.0085, +0.0146] |

## Fused retrieval (RRF of tower, item-CF, genre, popularity)

- Mean candidate union before truncation: 262.61
- Mean final candidates carrying each source: {'tower': 61.5, 'itemcf': 73.18, 'content': 25.66, 'popularity': 73.2}

## Hard misses: two-tower (aggregate only)

- candidate_miss (no target in top 100): {'decisions': 233, 'mean_targets': 3.549, 'mean_target_popularity_percentile': 0.2464, 'mean_target_head_share': 0.5406, 'by_prior_positives': {'1-4': 42, '5-19': 8, '20+': 183}}
- candidate_hit: {'decisions': 941, 'mean_targets': 7.371, 'mean_target_popularity_percentile': 0.1239, 'mean_target_head_share': 0.7812, 'by_prior_positives': {'1-4': 668, '5-19': 49, '20+': 224}}
- hit@10 crosstab vs itemcf: {'both': 251, 'tower_only': 260, 'itemcf_only': 124, 'neither': 539}
- Popularity percentile 0 = most popular title. Aggregates only, no viewer data.

## Selection (window C only)

- Rule: highest nDCG@10 on C; fall back to the simplest system whose paired difference from the best has a 95% CI that includes zero
- Best on C: **popularity** · Recommended: **popularity**
- Reason: popularity has the highest nDCG@10 on C
