# Feed latency benchmark: fixture

> **FIXTURE (fictional catalog) latency**

- Machine: Apple M4, 10 cores, macOS-26.5.2-arm64-arm-64bit, Python 3.12.13, torch threads 1, uvicorn workers 1
- Model: {'release_id': 'r-fdd5a78f13', 'tower_bundle': '181485bf5625', 'ranker_bundle': 'b1f30810acb8', 'pipeline': 'tower -> ranker_no_cf', 'code_revision': 'src-1d849421ee253667'}
- HTTP included: **True** (loopback); warm-up 50 requests; 40 sessions
- Sessions: 25% cold (blank), 75% warm (fictional profile or 5 API likes)
- Requests: 60% for_you, 25% tonight (random genre, a=0.5), 15% popular; k=10
- Server startup (incl. model load and verification): 0.83 s; first personalized request: 2.77 ms

| Concurrency | Requests | p50 ms | p95 ms | p99 ms | req/s | Failures | Fallback rate | Warm personalized p95 ms |
|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| 1 | 500 | 1.61 | 2.29 | 9.54 | 593.7 | 0 | 0.202 | 2.4 |
| 4 | 500 | 6.2 | 15.48 | 20.37 | 662.3 | 0 | 0.212 | 16.87 |

## Server-side stages at concurrency 4 (from response timings)

| Stage | p50 ms | p95 ms |
|---|---:|---:|
| retrieval | 0.7 | 1.85 |
| features | 0.48 | 1.25 |
| ranking | 2.05 | 3.88 |
| explain | 1.06 | 2.3 |
| serialization | 0.03 | 0.05 |
| total | 4.37 | 8.75 |

## By cohort and mode (concurrency 4)

| Cohort/mode | n | p50 ms | p95 ms |
|---|---:|---:|---:|
| cold/for_you | 69 | 1.97 | 4.93 |
| cold/tonight | 37 | 2.25 | 6.55 |
| cold/popular | 19 | 1.88 | 3.23 |
| warm/for_you | 218 | 6.76 | 16.17 |
| warm/tonight | 96 | 7.03 | 19.26 |
| warm/popular | 61 | 2.09 | 4.39 |

Target: warm end-to-end p95 < 150 ms for k=10 at concurrency 4 (spec target, not a claim). Met: **True**.

Warnings:
- single machine, loopback HTTP, one uvicorn worker; not a capacity test and not comparable to production traffic
