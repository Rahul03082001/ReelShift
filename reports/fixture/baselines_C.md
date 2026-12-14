# Baseline leaderboard: fixture, window C (validation)

> **FIXTURE (synthetic, original fictional data) - pipeline check only, NOT a research result**

- Code revision: `src-aa56ff0bea273d5c` · config `b043472127d85e5b` · seed 42
- Input events SHA-256: `e234cf2ec65dcba1…`
- Cutoffs (UTC): T0 = 2001-06-10T01:30:25+00:00, T1 = 2001-11-11T05:24:04+00:00, T2 = 2002-04-23T19:31:00+00:00
- Catalog (items with ≥1 A rating): 239 · genres: 14
- Hardware: Apple M4, 10 cores, Python 3.12.13
- Locked test window D opened: **False**

## Windows

| Window | Events | Users | Items |
|---|---:|---:|---:|
| A | 24581 | 791 | 239 |
| B | 6145 | 246 | 239 |
| C | 5120 | 191 | 239 |
| D | 5123 | 153 | 240 |

## Decisions (one per viewer)

- window users: 191
- primary decisions: 187
- evaluable decisions: 184
- primary zero eligible targets: 3
- window users without primary decision: 4
- cold decisions: 136
- cold evaluable decisions: 135
- fraction evaluable: 0.963351
- fraction no history: 0.712042
- targets total: 705
- targets per evaluable decision mean: 3.8315
- excluded positives seen: 0
- excluded positives outside catalog: 0
- horizon groups available: {1: 9, 2: 7, 3: 3, 4: 5, 5: 163}
- evaluable decisions by prior positives: {'1-4': 135, '5-19': 34, '20+': 15}

## Leaderboard (n = 184 positive-bearing decisions, budget 100, k = 10)

| Method | Recall@100 | nDCG@10 | HitRate@10 | Coverage@10 | Diversity@10 | Long-tail@10 | Candidate miss | Ranking miss | ms/decision |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| popularity | 0.8340 | 0.1801 | 0.5707 | 0.1674 | 0.7289 | 0.0022 | 0.0054 | 0.4239 | 0.0120 |
| content | 0.8359 | 0.1371 | 0.4837 | 0.8661 | 0.1909 | 0.6821 | 0.0272 | 0.4891 | 0.0230 |
| itemcf | 0.9246 | 0.3009 | 0.7500 | 0.4435 | 0.4758 | 0.2168 | 0.0054 | 0.2446 | 0.0590 |
| hybrid | 0.9238 | 0.2782 | 0.7065 | 0.4059 | 0.4139 | 0.1864 | 0.0109 | 0.2826 | 0.1450 |

## Paired bootstrap, nDCG@10 (resampling viewers, 95% interval)

| Baseline → Other | Baseline | Other | Abs. diff | 95% CI | Relative |
|---|---:|---:|---:|---|---:|
| popularity → content | 0.1801 | 0.1371 | -0.0430 | [-0.0808, -0.0015] | -23.9% |
| popularity → itemcf | 0.1801 | 0.3009 | +0.1208 | [+0.0866, +0.1561] | +67.1% |
| popularity → hybrid | 0.1801 | 0.2782 | +0.0981 | [+0.0622, +0.1336] | +54.5% |
| itemcf → hybrid | 0.3009 | 0.2782 | -0.0227 | [-0.0420, -0.0031] | -7.5% |

## nDCG@10 by prior positives in catalog

| Method | 1-4 | 5-19 | 20+ |
|---|---:|---:|---:|
| popularity | 0.1997 (n=135) | 0.1399 (n=34) | 0.0945 (n=15) |
| content | 0.1342 (n=135) | 0.1273 (n=34) | 0.1854 (n=15) |
| itemcf | 0.3155 (n=135) | 0.2622 (n=34) | 0.2573 (n=15) |
| hybrid | 0.2916 (n=135) | 0.2203 (n=34) | 0.2888 (n=15) |

## Paired nDCG@10 differences by slice (diagnostic)

| Slice | Baseline → Other | n | Abs. diff | 95% CI |
|---|---|---:|---:|---|
| 1-4 | popularity → itemcf | 135 | +0.1158 | [+0.0743, +0.1580] |
| 1-4 | popularity → hybrid | 135 | +0.0919 | [+0.0489, +0.1331] |
| 5-19 | popularity → itemcf | 34 | +0.1223 | [+0.0604, +0.1852] |
| 5-19 | popularity → hybrid | 34 | +0.0804 | [+0.0043, +0.1443] |
| 20+ | popularity → itemcf | 15 | +0.1628 | [+0.0605, +0.2578] |
| 20+ | popularity → hybrid | 15 | +0.1943 | [+0.1020, +0.2833] |

## Cold start (no prior history)

- 135 decisions · popularity nDCG@10 0.2256 · HitRate@10 0.7556 · Recall@100 0.8111
- All methods identical to popularity: True

## Fit (window A only)

- A events: 24581 · like matrix {'users': 789, 'items': 239, 'likes': 14186}
- item-CF: {'items': 239, 'items_with_no_likes': 2, 'pairs_before_truncation': 42798, 'pairs_after_truncation': 23352, 'neighbors_per_item': 100, 'shrinkage': 10.0, 'similarity_matrix_bytes': 281184}
- fit seconds: 0.012 · total seconds: 0.139

Metric hand check (prompt example): {'recall@3': 0.5, 'hit@3': 1.0, 'ndcg@3': 0.386853, 'passed': True}
