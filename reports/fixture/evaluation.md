# ReelShift evaluation: fixture

> **FIXTURE (synthetic) - pipeline check only, NOT a research result** · **Status: final: locked test opened**

Offline and predictive: a target is a title the viewer later rated 4 or 5. These are not clicks, views or purchases, and no number here is an A/B test.

## Data and protocol

- Input events SHA-256 `e234cf2ec65dcba1…`; catalog 239 titles (rated at least once in A).
- Cutoffs (UTC): T0 2001-06-10T01:30:25+00:00, T1 2001-11-11T05:24:04+00:00, T2 2002-04-23T19:31:00+00:00. A < T0 ≤ B < T1 ≤ C < T2 ≤ D.
- Windows: A 24,581 events, 791 viewers; B 6,145 events, 246 viewers; C 5,120 events, 191 viewers; D 5,123 events, 153 viewers
- Candidate budget 100, k = 10, primary metric nDCG@10, paired bootstrap over viewers, 95% CI; seeds {'python': 42, 'numpy': 42, 'torch': 42}.
- Hardware: Apple M4, 10 cores, Python 3.12.13.

## Validation, window C (184 decisions, same for every system)

- 191 viewers in C; 184 evaluable decisions (96.3% of primary decisions); 136 cold (no history), evaluated separately.
- By prior likes: {'1-4': 135, '5-19': 34, '20+': 15}.

| System | Recall@100 | nDCG@10 | HitRate@10 | Coverage@10 | Diversity@10 | Long-tail@10 | Report |
|---|---:|---:|---:|---:|---:|---:|---|
| popularity | 0.8340 | 0.1801 | 0.5707 | 0.1674 | 0.7289 | 0.0022 | baselines_C |
| content | 0.8359 | 0.1371 | 0.4837 | 0.8661 | 0.1909 | 0.6821 | baselines_C |
| itemcf **(chosen)** | 0.9246 | 0.3009 | 0.7500 | 0.4435 | 0.4758 | 0.2168 | baselines_C |
| hybrid | 0.9238 | 0.2782 | 0.7065 | 0.4059 | 0.4139 | 0.1864 | baselines_C |
| tower | 0.9098 | 0.2888 | 0.7174 | 0.5732 | 0.5602 | 0.2505 | retrieval_C |
| tower_long_only | 0.9155 | 0.2920 | 0.7174 | 0.4937 | 0.5577 | 0.2196 | retrieval_C |
| tower_no_logq | 0.8262 | 0.2033 | 0.5652 | 0.9665 | 0.4864 | 0.6413 | retrieval_C |
| tower_seed43 | 0.9163 | 0.3050 | 0.7228 | 0.5021 | 0.5548 | 0.1962 | retrieval_C |
| fused | 0.9208 | 0.2941 | 0.7446 | 0.4351 | 0.4375 | 0.1880 | retrieval_C |
| pool_popularity | 0.9098 | 0.1812 | 0.5815 | 0.1715 | 0.7300 | 0.0022 | validation_C |
| pool_rrf | 0.9098 | 0.2941 | 0.7446 | 0.4351 | 0.4375 | 0.1880 | validation_C |
| ranker | 0.9098 | 0.3025 | 0.7337 | 0.4686 | 0.5144 | 0.1641 | validation_C |
| ranker_no_cf | 0.9098 | 0.3044 | 0.7283 | 0.4686 | 0.5591 | 0.1310 | validation_C |
| ranker_no_recent | 0.9155 | 0.2897 | 0.7065 | 0.5439 | 0.5501 | 0.1647 | validation_C |

**Selection (C only):** highest nDCG@10 on C; fall back to the simplest system whose paired difference from the best has a 95% CI that includes zero. Best on C: ranker_no_cf; chosen: **itemcf**. ranker_no_cf is best on C but its nDCG@10 gain over the simpler itemcf (+0.0035, 95% CI [-0.0176, +0.0247]) includes zero, so the simpler system is preferred.
Chosen vs popularity on C: nDCG@10 +0.1208 [+0.0866, +0.1561].

Key paired differences on C (nDCG@10, 95% CI):

- popularity → itemcf: +0.1208 [+0.0866, +0.1561]
- popularity → tower: +0.1087 [+0.0749, +0.1419]
- tower_long_only → tower: -0.0032 [-0.0242, +0.0181]
- popularity → ranker: +0.1225 [+0.0891, +0.1531]
- itemcf → ranker: +0.0017 [-0.0176, +0.0203]
- popularity → ranker_no_cf: +0.1244 [+0.0910, +0.1565]
- ranker_no_cf → ranker: -0.0019 [-0.0167, +0.0121]
- ranker_no_recent → ranker: +0.0128 [-0.0058, +0.0316]

Taste-shift slice (threshold 0.436111 from B): shift n=6; stable n=18; undefined (<10 positives) n=160.

## Locked test, window D

- Frozen 2026-12-13T22:44:59+00:00: champion **itemcf**, code `src-aa56ff0bea273d5c`, manifest `895ed83257911079`. Planned comparisons: popularity → itemcf, tower → itemcf, fused → itemcf, hybrid → itemcf, ranker_no_cf → ranker, ranker_no_recent → ranker, tower_long_only → tower, popularity → tower.
- Opened 2026-12-13T22:45:00+00:00 (attempt 1); 150 evaluable decisions.
- **Primary: itemcf vs popularity, nDCG@10 0.3336 vs 0.2024, difference +0.1311 [+0.0882, +0.1717].**

| System | Recall@100 | nDCG@10 | HitRate@10 | Coverage@10 |
|---|---:|---:|---:|---:|
| popularity | 0.8010 | 0.2024 | 0.6333 | 0.1715 |
| content | 0.8834 | 0.1557 | 0.5467 | 0.8996 |
| itemcf **(champion)** | 0.9162 | 0.3336 | 0.8333 | 0.4561 |
| hybrid | 0.9298 | 0.3020 | 0.7933 | 0.4017 |
| tower_long_only | 0.9366 | 0.3490 | 0.9067 | 0.5021 |
| tower | 0.9271 | 0.3248 | 0.8333 | 0.5732 |
| fused | 0.9266 | 0.3327 | 0.8200 | 0.4351 |
| pool_popularity | 0.9271 | 0.2031 | 0.6333 | 0.1757 |
| pool_rrf | 0.9271 | 0.3327 | 0.8200 | 0.4351 |
| ranker_no_cf | 0.9271 | 0.3304 | 0.8333 | 0.4644 |
| ranker_no_recent | 0.9366 | 0.3314 | 0.8333 | 0.5356 |
| ranker | 0.9271 | 0.3285 | 0.8200 | 0.4686 |

Planned comparisons on D:

- popularity → itemcf: +0.1311 [+0.0882, +0.1717]
- tower → itemcf: +0.0088 [-0.0172, +0.0355]
- fused → itemcf: +0.0008 [-0.0208, +0.0222]
- hybrid → itemcf: +0.0316 [+0.0099, +0.0557]
- ranker_no_cf → ranker: -0.0019 [-0.0166, +0.0127]
- ranker_no_recent → ranker: -0.0030 [-0.0243, +0.0182]
- tower_long_only → tower: -0.0242 [-0.0491, -0.0017]
- popularity → tower: +0.1224 [+0.0811, +0.1618]

## Latency (local)

Apple M4, 10 cores, 1 uvicorn worker, torch threads 1; HTTP included: True; 50 warm-up requests; 25% cold (blank), 75% warm (fictional profile or 5 API likes); 60% for_you, 25% tonight (random genre, a=0.5), 15% popular; k=10; model tower -> ranker_no_cf (r-fdd5a78f13).

| Concurrency | Requests | p50 ms | p95 ms | p99 ms | req/s | Failures | Warm personalized p95 ms |
|---:|---:|---:|---:|---:|---:|---:|---:|
| 1 | 500 | 1.61 | 2.29 | 9.54 | 593.7 | 0 | 2.4 |
| 4 | 500 | 6.2 | 15.48 | 20.37 | 662.3 | 0 | 16.87 |

Target: warm end-to-end p95 < 150 ms for k=10 at concurrency 4 (spec target, not a claim). Met: True.

Caveats: single machine, loopback HTTP, one uvicorn worker; not a capacity test and not comparable to production traffic.

## Failure analysis (aggregate only)

- Ranker on C: candidate miss rate 0.01087 (no target in the tower's 100: reordering cannot help), ranking miss rate 0.255435 (a target was in the pool but not in the top 10).
- Wins and losses vs popularity on C, as aggregate profiles: wins (only ranker hits@10): 40 decisions; losses (only popularity hits@10): 10 decisions

## Online experiment (designed, not run)

- status: designed, not run; nothing here is an A/B test result
- primary metric: save events per eligible feed session
- denominator: feed sessions that rendered at least one personalized or fallback slate
- attribution window: saves within the same session, up to 30 minutes after the slate
- randomization unit: viewer (account), sticky for the whole experiment
- arms: control = popularity feed; treatment = frozen champion pipeline
- guardrails: hides per session, error rate, fallback rate, p95 feed latency, empty or short slates
- missing data: sessions with failed feed requests stay in the denominator with zero saves (intention to treat); logging gaps are reported, not imputed
- stopping rule: fixed horizon from a power calculation on pre-period save rates; no peeking-based early stop; guardrail breach stops the treatment

## Provenance

- baselines_C: code `src-aa56ff0bea273d5c`, config `b043472127d85e5b`
- retrieval_C: code `src-aa56ff0bea273d5c`, config `b043472127d85e5b`
- validation_C: code `src-aa56ff0bea273d5c`, config `b043472127d85e5b`
- final_test_D: code `src-aa56ff0bea273d5c`, config `b043472127d85e5b`
