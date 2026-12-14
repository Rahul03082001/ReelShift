# Operations (local demo service)

Everything here runs on one machine. Nothing is deployed, and no command below touches a
remote service.

## Day-to-day commands

| Task | Command | Output |
| --- | --- | --- |
| Serve the API and UI | `make serve DATA=fixture` (or `DATA=ml-1m`) | <http://127.0.0.1:8765> |
| Check readiness | `curl -s localhost:8765/health/ready` | `ready`, `degraded` or `not_ready` (below) |
| Aggregate counters | `curl -s localhost:8765/v1/metrics` | feeds by mode, fallbacks by reason, empty/short slates, client errors, latency percentiles |
| Load test | `make benchmark DATA=ml-1m` | `reports/ml-1m/benchmark.{json,md}` |
| Scripted demo with assertions | `make demo DATA=ml-1m` | exit 0 only if every step's check passes |
| Release models | `make release DATA=ml-1m` | new `local/ml-1m/releases/r-…`, promoted only if it verifies |
| Verify the live release | `make verify-release DATA=ml-1m` | exit 2 if degraded |
| Roll back | `make rollback DATA=ml-1m`, then restart `make serve` | CURRENT ← PREVIOUS |

## Safe artifact promotion

1. Train and fit offline: `make train`, then `make ranker`. The HTTP process never trains.
2. `make release` copies the tower and the configured ranker into an immutable directory.
   It writes `release.json` with the SHA-256 of every file, the bundle IDs, the data hash and
   the code revision.
3. Before switching CURRENT, promotion loads the copy and checks:
   - checksums;
   - the catalog digest against the current catalog;
   - that the ranker was fit on this exact tower bundle;
   - the data hash.
   Any failure leaves CURRENT untouched.
4. The old CURRENT becomes PREVIOUS. Restart `make serve` to load the new release.
5. If CURRENT later fails verification at startup, the server serves PREVIOUS and reports
   `degraded`. With no valid release at all, it serves the labelled popularity list.

A production refit (new data or new training) must go through `make release` again. That
creates a new release ID, and it does not inherit the locked-test result.

## Freezing and the locked test (Milestone 5)

- `make freeze DATA=ml-1m` copies the models the locked test will score into
  `local/ml-1m/frozen/`. It records the data hash, config, code revision, champion,
  comparators and planned comparisons, and checksums every file. It never reads window D.
  It refuses unless `reports/ml-1m/validation_C.json` was produced by the current code,
  config and data.
- `make final-test DATA=ml-1m CONFIRM=1` opens window D **once**. It refuses if the data,
  config, code or any frozen file changed since the freeze. The attempt is recorded before
  D is read, so a crash still counts. A second run is refused; a forced rerun needs
  `FORCE_RERUN='<reason>'` and is labelled as forced in every report.
- `make report` rebuilds `reports/metrics.json` and `reports/evaluation.md` from the
  aggregate reports. Until the test is opened, it says the result is validation-only.
- Any edit under `src/` or to `configs/default.toml` changes the code revision. After an
  edit, re-run `make validate` and `make freeze FORCE=1`. Re-freezing is refused once the
  locked test has been opened.

## Readiness and fallback

The service is `make serve` (one uvicorn worker, `http://127.0.0.1:8765`). It never trains.
Check it with `curl -s localhost:8765/health/ready` and `curl -s localhost:8765/v1/metrics`.
Metrics are aggregate counters only: no session tokens, histories or user IDs.

### Readiness states

| `/health/ready` | Meaning | Feeds |
| --- | --- | --- |
| `200 {"status": "ready", "pointer": "CURRENT"}` | The CURRENT release verified | Personalized |
| `200 {"status": "degraded", "pointer": "PREVIOUS"}` | CURRENT failed verification; the previous known-good release is serving. `problems` says why | Personalized (older model) |
| `200 {"status": "degraded", "release": null}` | No release verified | Popularity fallback, labelled `model_unavailable` |
| `503 {"status": "not_ready"}` | Prepared data missing (`make prepare`) | None |

## Stale or bad artifacts

Symptoms: readiness is `degraded`, `problems` mentions checksums, catalog or bundle IDs.

1. `make verify-release DATA=<data>` prints exactly which file or component failed.
2. If CURRENT is bad and PREVIOUS is good: `make rollback DATA=<data>`, then restart
   `make serve`. Readiness returns to `ready`.
3. If the models are stale (the data was re-prepared, so the hash differs), rebuild:
   `make train`, `make ranker`, `make release`. `release` refuses to promote anything that
   does not verify against the current data and catalog.
4. A ranker fit on a different tower bundle is refused (`refit the ranker`). Run
   `make ranker` and then `make release`.

Never edit files inside `local/<data>/releases/<id>/`: releases are immutable snapshots,
and any change is caught by the checksums in `release.json`.

## Empty or short feeds

- `short: true` with fewer than `k` items means the viewer has liked or hidden nearly every
  title. This is honest, not an error: the service never pads with seen titles. Undo a
  hide or reset the demo.
- The `slate:empty` and `slate:short` counters in `/v1/metrics` track how often this happens.
- `slate:excluded_item_leak` must stay 0. If it ever rises, a liked or hidden title was
  recommended: stop and investigate (`tests/test_serving.py` covers this).

## Slow requests

1. Each feed response carries `timings_ms`, split into retrieval, features, ranking,
   explanation, serialization and total, plus a `trace_id`. The local log has the same
   fields.
2. Personalized scoring has a budget (`[serving] timeout_ms`, 1,500 ms). Past it, the
   viewer gets the popularity list labelled `timeout`, and `fallback:timeout` increments.
3. Re-measure with `make benchmark DATA=<data>` and compare with
   `reports/<data>/benchmark.md`.
4. Known limit: one worker and Python's GIL. Throughput barely rises from concurrency 1 to
   4 (`benchmark.md`). Scale with more workers (`uvicorn --workers N`; each loads its own
   copy of the models and baselines; memory per worker is not yet measured), not threads.

## Sessions

- Sessions expire after 120 idle minutes (`[serving] session_ttl_minutes`). An expired
  cookie gets `401 session_expired`, and the UI starts a new session.
- The session database is `local/<data>/serving/state.sqlite3`. It holds demo feedback only:
  hashed tokens, fictional or visitor-created likes and hides. Delete the file to wipe
  every demo session.
