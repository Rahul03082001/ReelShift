# Résumé evidence

Each claim maps to the command that produces it and the artifact that holds the number. A
claim without evidence is listed as **pending**, not as a bullet. Dates are those recorded
in the reports.

## Claims with evidence

| Claim | Command | Artifact |
| --- | --- | --- |
| Built a two-stage movie feed: a PyTorch two-tower retriever (100 candidates) and an XGBoost `rank:ndcg` ranker. Evaluated on 1,174 viewers and a 3,575-title catalog from MovieLens 1M, one decision per viewer in a held-out time window | `make train DATA=ml-1m`, `make ranker DATA=ml-1m`, `make validate DATA=ml-1m` | `reports/ml-1m/validation_C.md` |
| On validation, the learned ranker improved nDCG@10 over item-CF from 0.0734 to 0.1075: +0.0342, 95% CI [+0.0251, +0.0428] | `make validate DATA=ml-1m` | `reports/ml-1m/validation_C.md` (paired bootstrap) |
| Measured trade-off against the strongest baseline (popularity): the served pipeline matched its nDCG@10 within noise (+0.0027, CI [−0.0040, +0.0094]). It raised catalog coverage@10 from 3.4% to 21.5%, and long-tail slots from 0% to 9.8% | `make validate DATA=ml-1m` | `reports/ml-1m/validation_C.md`, `reports/evaluation.md` |
| Two-tower retrieval reached Recall@100 0.397, vs 0.369 for popularity and 0.320 for item-CF, under a fixed 100-candidate budget | `make retrieve-eval DATA=ml-1m` | `reports/ml-1m/retrieval_C.md` |
| Served 10 recommendations through FastAPI at 7.4 ms p95 (HTTP included) over 500 requests at concurrency 4 on an Apple M4 laptop (local benchmark, one worker). The service supports immediate feedback, exclusions and undo | `make benchmark DATA=ml-1m` | `reports/ml-1m/benchmark.md` |
| Idempotent feedback with optimistic versions, latest-only undo, verified releases with rollback, and labelled fallbacks; 88 automated tests and 5 Playwright end-to-end tests | `make check`, `make e2e` | `tests/`, `web/e2e/` |
| Time-honest protocol: chronological windows, ties never split, leakage tests, and a locked test window that a frozen manifest guards and that runs once | `make freeze DATA=ml-1m`, `make final-test DATA=ml-1m CONFIRM=1` | `reports/ml-1m/frozen_manifest.json`, `tests/test_release_protocol.py` |
| On a locked chronological test (1,326 viewers, evaluated once), the served pipeline matched the strongest baseline, popularity, on nDCG@10 (0.0744 vs 0.0708; +0.0037, CI [−0.0028, +0.0103]). It raised catalog coverage@10 from 4.0% to 26.6%, and beat the retriever's own order by +0.0084 (CI [+0.0034, +0.0139]) | `make final-test DATA=ml-1m CONFIRM=1` | `reports/ml-1m/final_test_D.md` |

## Pending experiments (not claims)

| Would-be claim | What is missing | Command |
| --- | --- | --- |
| "Improved nDCG@10 over popularity on a locked test" | **Not supported:** the locked test found no distinguishable difference. Use the trade-off claim above instead | none: the test has been run once |
| Any engagement, click or retention lift | A randomized online experiment (design in `reports/evaluation.md`). Never claim this from offline numbers | none: needs real users |
| Ranker robustness across seeds | Only the tower has a second seed (−0.0044 [−0.0105, +0.0017]); the ranker has one | not implemented |
| Production latency or capacity | One machine, one worker, loopback HTTP | not measured |

Do not describe scripted demo feedback as users, offline metrics as business lift, or this
portfolio project as professional experience.
