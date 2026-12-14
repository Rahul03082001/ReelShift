# ReelShift evaluation: ml-1m

> **MovieLens 1M (offline, predictive)** · **Status: final: locked test opened**

Offline and predictive: a target is a title the viewer later rated 4 or 5. These are not clicks, views or purchases, and no number here is an A/B test.

## Data and protocol

- Input events SHA-256 `3ae2f3ccbbbdcd5d…`; catalog 3575 titles (rated at least once in A).
- Cutoffs (UTC): T0 2000-11-20T02:39:25+00:00, T1 2000-11-26T06:42:19+00:00, T2 2000-12-17T20:01:10+00:00. A < T0 ≤ B < T1 ≤ C < T2 ≤ D.
- Windows: A 600,124 events, 4,082 viewers; B 150,027 events, 1,233 viewers; C 125,029 events, 1,223 viewers; D 125,029 events, 1,367 viewers
- Candidate budget 100, k = 10, primary metric nDCG@10, paired bootstrap over viewers, 95% CI; seeds {'python': 42, 'numpy': 42, 'torch': 42}.
- Hardware: Apple M4, 10 cores, Python 3.12.13.

## Validation, window C (1174 decisions, same for every system)

- 1223 viewers in C; 1174 evaluable decisions (96.0% of primary decisions); 711 cold (no history), evaluated separately.
- By prior likes: {'1-4': 710, '5-19': 57, '20+': 407}.

| System | Recall@100 | nDCG@10 | HitRate@10 | Coverage@10 | Diversity@10 | Long-tail@10 | Report |
|---|---:|---:|---:|---:|---:|---:|---|
| popularity | 0.3692 | 0.1025 | 0.4182 | 0.0341 | 0.6784 | 0.0000 | baselines_C |
| content | 0.0875 | 0.0232 | 0.1184 | 0.3194 | 0.0949 | 0.2545 | baselines_C |
| itemcf | 0.3195 | 0.0734 | 0.3194 | 0.1787 | 0.6003 | 0.0174 | baselines_C |
| hybrid | 0.3322 | 0.0738 | 0.3586 | 0.1206 | 0.5317 | 0.0072 | baselines_C |
| tower | 0.3967 | 0.0984 | 0.4353 | 0.2285 | 0.6026 | 0.1013 | retrieval_C |
| tower_long_only | 0.3988 | 0.0942 | 0.4344 | 0.1969 | 0.5981 | 0.0875 | retrieval_C |
| tower_no_logq | 0.2004 | 0.0374 | 0.1831 | 0.5547 | 0.5323 | 0.7158 | retrieval_C |
| tower_seed43 | 0.3989 | 0.0940 | 0.4302 | 0.2327 | 0.6093 | 0.0825 | retrieval_C |
| fused | 0.3873 | 0.0916 | 0.4174 | 0.1049 | 0.5903 | 0.0034 | retrieval_C |
| pool_popularity | 0.3967 | 0.1008 | 0.4174 | 0.0730 | 0.6800 | 0.0000 | validation_C |
| pool_rrf | 0.3967 | 0.0912 | 0.4114 | 0.1228 | 0.5973 | 0.0047 | validation_C |
| ranker | 0.3967 | 0.1075 | 0.4591 | 0.1807 | 0.6388 | 0.0660 | validation_C |
| ranker_no_cf **(chosen)** | 0.3967 | 0.1052 | 0.4557 | 0.2148 | 0.6332 | 0.0979 | validation_C |
| ranker_no_recent | 0.3988 | 0.1090 | 0.4642 | 0.1172 | 0.6417 | 0.0544 | validation_C |

**Selection (C only):** highest nDCG@10 on C; fall back to the simplest system whose paired difference from the best has a 95% CI that includes zero. Best on C: ranker_no_recent; chosen: **ranker_no_cf**. ranker_no_recent is best on C but its nDCG@10 gain over the simpler ranker_no_cf (+0.0038, 95% CI [-0.0017, +0.0091]) includes zero, so the simpler system is preferred.
Chosen vs popularity on C: nDCG@10 +0.0027 [-0.0040, +0.0094].

Key paired differences on C (nDCG@10, 95% CI):

- popularity → itemcf: -0.0291 [-0.0381, -0.0207]
- popularity → tower: -0.0041 [-0.0128, +0.0041]
- tower_long_only → tower: +0.0041 [-0.0026, +0.0111]
- popularity → ranker: +0.0051 [-0.0017, +0.0117]
- itemcf → ranker: +0.0342 [+0.0251, +0.0428]
- popularity → ranker_no_cf: +0.0027 [-0.0040, +0.0094]
- ranker_no_cf → ranker: +0.0023 [-0.0009, +0.0057]
- ranker_no_recent → ranker: -0.0015 [-0.0064, +0.0038]

Taste-shift slice (threshold 0.578182 from B): shift n=110; stable n=327; undefined (<10 positives) n=737.

## Locked test, window D

- Frozen 2026-12-13T22:45:05+00:00: champion **ranker_no_cf**, code `src-aa56ff0bea273d5c`, manifest `c8f4559f4a8ed535`. Planned comparisons: popularity → ranker_no_cf, itemcf → ranker_no_cf, tower → ranker_no_cf, fused → ranker_no_cf, hybrid → ranker_no_cf, ranker_no_cf → ranker, ranker_no_recent → ranker, tower_long_only → tower, popularity → itemcf, popularity → tower.
- Opened 2026-12-14T01:08:53+00:00 (attempt 1); 1326 evaluable decisions.
- **Primary: ranker_no_cf vs popularity, nDCG@10 0.0744 vs 0.0708, difference +0.0037 [-0.0028, +0.0103].**

| System | Recall@100 | nDCG@10 | HitRate@10 | Coverage@10 |
|---|---:|---:|---:|---:|
| popularity | 0.3207 | 0.0708 | 0.2866 | 0.0403 |
| content | 0.0909 | 0.0194 | 0.0890 | 0.3077 |
| itemcf | 0.2881 | 0.0680 | 0.2609 | 0.1301 |
| hybrid | 0.2914 | 0.0597 | 0.2700 | 0.0973 |
| tower_long_only | 0.3127 | 0.0599 | 0.2647 | 0.2453 |
| tower | 0.3169 | 0.0660 | 0.2730 | 0.2750 |
| fused | 0.3280 | 0.0732 | 0.3122 | 0.1200 |
| pool_popularity | 0.3169 | 0.0753 | 0.3024 | 0.0931 |
| pool_rrf | 0.3169 | 0.0737 | 0.3167 | 0.1485 |
| ranker_no_cf **(champion)** | 0.3169 | 0.0744 | 0.3137 | 0.2657 |
| ranker_no_recent | 0.3127 | 0.0713 | 0.3032 | 0.1572 |
| ranker | 0.3169 | 0.0741 | 0.3009 | 0.2316 |

Planned comparisons on D:

- popularity → ranker_no_cf: +0.0037 [-0.0028, +0.0103]
- itemcf → ranker_no_cf: +0.0064 [-0.0018, +0.0138]
- tower → ranker_no_cf: +0.0084 [+0.0034, +0.0139]
- fused → ranker_no_cf: +0.0013 [-0.0051, +0.0078]
- hybrid → ranker_no_cf: +0.0148 [+0.0073, +0.0219]
- ranker_no_cf → ranker: -0.0003 [-0.0040, +0.0031]
- ranker_no_recent → ranker: +0.0028 [-0.0036, +0.0086]
- tower_long_only → tower: +0.0061 [-0.0006, +0.0125]
- popularity → itemcf: -0.0028 [-0.0100, +0.0046]
- popularity → tower: -0.0048 [-0.0129, +0.0034]

## Latency (local)

Apple M4, 10 cores, 1 uvicorn worker, torch threads 1; HTTP included: True; 50 warm-up requests; 25% cold (blank), 75% warm (fictional profile or 5 API likes); 60% for_you, 25% tonight (random genre, a=0.5), 15% popular; k=10; model tower -> ranker_no_cf (r-82dfbdbba9).

| Concurrency | Requests | p50 ms | p95 ms | p99 ms | req/s | Failures | Warm personalized p95 ms |
|---:|---:|---:|---:|---:|---:|---:|---:|
| 1 | 500 | 2.37 | 2.54 | 2.65 | 509.7 | 0 | 2.54 |
| 4 | 500 | 6.22 | 7.39 | 11.19 | 803.8 | 0 | 7.55 |

Target: warm end-to-end p95 < 150 ms for k=10 at concurrency 4 (spec target, not a claim). Met: True.

Caveats: single machine, loopback HTTP, one uvicorn worker; not a capacity test and not comparable to production traffic.

## Failure analysis (aggregate only)

- Ranker on C: candidate miss rate 0.198467 (no target in the tower's 100: reordering cannot help), ranking miss rate 0.342419 (a target was in the pool but not in the top 10).
- Wins and losses vs popularity on C, as aggregate profiles: wins (only ranker hits@10): 131 decisions; losses (only popularity hits@10): 83 decisions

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
