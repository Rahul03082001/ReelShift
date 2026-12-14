# Baseline leaderboard: ml-1m, window C (validation)

> **MovieLens 1M - validation window C (offline, predictive)**

- Code revision: `src-aa56ff0bea273d5c` · config `b043472127d85e5b` · seed 42
- Input events SHA-256: `3ae2f3ccbbbdcd5d…`
- Cutoffs (UTC): T0 = 2000-11-20T02:39:25+00:00, T1 = 2000-11-26T06:42:19+00:00, T2 = 2000-12-17T20:01:10+00:00
- Catalog (items with ≥1 A rating): 3575 · genres: 18
- Hardware: Apple M4, 10 cores, Python 3.12.13
- Locked test window D opened: **False**

## Windows

| Window | Events | Users | Items |
|---|---:|---:|---:|
| A | 600124 | 4082 | 3575 |
| B | 150027 | 1233 | 3465 |
| C | 125029 | 1223 | 3373 |
| D | 125029 | 1367 | 3444 |

## Decisions (one per viewer)

- window users: 1223
- primary decisions: 1219
- evaluable decisions: 1174
- primary zero eligible targets: 45
- window users without primary decision: 4
- cold decisions: 711
- cold evaluable decisions: 708
- fraction evaluable: 0.959935
- fraction no history: 0.581357
- targets total: 7763
- targets per evaluable decision mean: 6.6124
- excluded positives seen: 0
- excluded positives outside catalog: 8
- horizon groups available: {1: 63, 2: 60, 3: 43, 4: 26, 5: 1027}
- evaluable decisions by prior positives: {'1-4': 710, '5-19': 57, '20+': 407}

## Leaderboard (n = 1174 positive-bearing decisions, budget 100, k = 10)

| Method | Recall@100 | nDCG@10 | HitRate@10 | Coverage@10 | Diversity@10 | Long-tail@10 | Candidate miss | Ranking miss | ms/decision |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| popularity | 0.3692 | 0.1025 | 0.4182 | 0.0341 | 0.6784 | 0.0000 | 0.2053 | 0.3765 | 0.1110 |
| content | 0.0875 | 0.0232 | 0.1184 | 0.3194 | 0.0949 | 0.2545 | 0.6678 | 0.2138 | 0.2110 |
| itemcf | 0.3195 | 0.0734 | 0.3194 | 0.1787 | 0.6003 | 0.0174 | 0.2632 | 0.4174 | 0.1740 |
| hybrid | 0.3322 | 0.0738 | 0.3586 | 0.1206 | 0.5317 | 0.0072 | 0.2342 | 0.4072 | 0.5390 |

## Paired bootstrap, nDCG@10 (resampling viewers, 95% interval)

| Baseline → Other | Baseline | Other | Abs. diff | 95% CI | Relative |
|---|---:|---:|---:|---|---:|
| popularity → content | 0.1025 | 0.0232 | -0.0793 | [-0.0887, -0.0707] | -77.3% |
| popularity → itemcf | 0.1025 | 0.0734 | -0.0291 | [-0.0381, -0.0207] | -28.4% |
| popularity → hybrid | 0.1025 | 0.0738 | -0.0287 | [-0.0364, -0.0210] | -28.0% |
| itemcf → hybrid | 0.0734 | 0.0738 | +0.0004 | [-0.0057, +0.0064] | +0.6% |

## nDCG@10 by prior positives in catalog

| Method | 1-4 | 5-19 | 20+ |
|---|---:|---:|---:|
| popularity | 0.1318 (n=710) | 0.0910 (n=57) | 0.0529 (n=407) |
| content | 0.0252 (n=710) | 0.0411 (n=57) | 0.0172 (n=407) |
| itemcf | 0.0838 (n=710) | 0.0693 (n=57) | 0.0558 (n=407) |
| hybrid | 0.0883 (n=710) | 0.0739 (n=57) | 0.0486 (n=407) |

## Paired nDCG@10 differences by slice (diagnostic)

| Slice | Baseline → Other | n | Abs. diff | 95% CI |
|---|---|---:|---:|---|
| 1-4 | popularity → itemcf | 710 | -0.0480 | [-0.0604, -0.0353] |
| 1-4 | popularity → hybrid | 710 | -0.0435 | [-0.0555, -0.0326] |
| 5-19 | popularity → itemcf | 57 | -0.0217 | [-0.0561, +0.0090] |
| 5-19 | popularity → hybrid | 57 | -0.0171 | [-0.0517, +0.0157] |
| 20+ | popularity → itemcf | 407 | +0.0029 | [-0.0090, +0.0132] |
| 20+ | popularity → hybrid | 407 | -0.0044 | [-0.0154, +0.0052] |

## Cold start (no prior history)

- 708 decisions · popularity nDCG@10 0.1372 · HitRate@10 0.5989 · Recall@100 0.4466
- All methods identical to popularity: True

## Fit (window A only)

- A events: 600124 · like matrix {'users': 4079, 'items': 3575, 'likes': 350155}
- item-CF: {'items': 3575, 'items_with_no_likes': 175, 'pairs_before_truncation': 6189800, 'pairs_after_truncation': 335945, 'neighbors_per_item': 100, 'shrinkage': 10.0, 'similarity_matrix_bytes': 4045644}
- fit seconds: 1.729 · total seconds: 4.046

Metric hand check (prompt example): {'recall@3': 0.5, 'hit@3': 1.0, 'ndcg@3': 0.386853, 'passed': True}
