# Feed latency benchmark: ml-1m

> **ml-1m latency (local, offline-trained models)**

- Machine: Apple M4, 10 cores, macOS-26.5.2-arm64-arm-64bit, Python 3.12.13, torch threads 1, uvicorn workers 1
- Model: {'release_id': 'r-82dfbdbba9', 'tower_bundle': '6dfbaba19e77', 'ranker_bundle': 'a0046f13c5be', 'pipeline': 'tower -> ranker_no_cf', 'code_revision': 'src-5cf792999c8cc5a8'}
- HTTP included: **True** (loopback); warm-up 50 requests; 40 sessions
- Sessions: 25% cold (blank), 75% warm (fictional profile or 5 API likes)
- Requests: 60% for_you, 25% tonight (random genre, a=0.5), 15% popular; k=10
- Server startup (incl. model load and verification): 2.63 s; first personalized request: 3.72 ms

| Concurrency | Requests | p50 ms | p95 ms | p99 ms | req/s | Failures | Fallback rate | Warm personalized p95 ms |
|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| 1 | 500 | 2.37 | 2.54 | 2.65 | 509.7 | 0 | 0.192 | 2.54 |
| 4 | 500 | 6.22 | 7.39 | 11.19 | 803.8 | 0 | 0.2 | 7.55 |

## Server-side stages at concurrency 4 (from response timings)

| Stage | p50 ms | p95 ms |
|---|---:|---:|
| retrieval | 0.85 | 1.43 |
| features | 1.33 | 1.68 |
| ranking | 1.54 | 2.03 |
| explain | 0.94 | 1.38 |
| serialization | 0.02 | 0.03 |
| total | 4.72 | 5.73 |

## By cohort and mode (concurrency 4)

| Cohort/mode | n | p50 ms | p95 ms |
|---|---:|---:|---:|
| cold/for_you | 63 | 1.9 | 2.44 |
| cold/tonight | 37 | 2.07 | 2.46 |
| cold/popular | 22 | 1.76 | 2.09 |
| warm/for_you | 222 | 6.62 | 7.62 |
| warm/tonight | 91 | 6.62 | 7.41 |
| warm/popular | 65 | 1.78 | 2.21 |

Target: warm end-to-end p95 < 150 ms for k=10 at concurrency 4 (spec target, not a claim). Met: **True**.

Warnings:
- single machine, loopback HTTP, one uvicorn worker; not a capacity test and not comparable to production traffic
