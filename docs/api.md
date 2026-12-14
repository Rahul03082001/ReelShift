# API reference (demo service)

Interactive schema: `http://127.0.0.1:8765/api/docs` while `make serve` runs.
Every error is `{"error": {"code": "...", "message": "..."}}` with a 4xx status.

| Endpoint | Purpose | Notes |
| --- | --- | --- |
| `POST /v1/sessions` `{"profile": "nova" \| "juno" \| "blank"}` | New isolated demo session | Sets the `rs_session` cookie (HttpOnly, SameSite=Strict). On MovieLens only `blank` exists: no visitor can pick a MovieLens user |
| `GET /v1/sessions/current` | Likes, hides, state version, last event | 401 if missing or expired |
| `DELETE /v1/sessions/current` | Reset: delete this session's feedback | Other sessions untouched |
| `GET /v1/feed?mode=for_you\|popular\|tonight&k=10[&genre=Comedy&strength=0.5]` | Ranked unseen titles | `k` in 1-50; `genre` must be in `/v1/profiles` `genres`; `strength` finite in [0, 1]; genre and strength only with `tonight` |
| `POST /v1/feedback` | Like or hide one title | Body: `event_id`, `item_id`, `action` (`like`/`hide`), `expected_version`, optional `request_id`. Same ID and body: replayed, `applied: false`. Same ID, different body: 409 `event_conflict`. Wrong version: 409 `stale_state` |
| `POST /v1/undo` `{"event_id", "expected_version"}` | Undo the most recent applied action | Undoing it again is a no-op (`applied: false`). An older event: 409 `not_latest` |
| `GET /v1/profiles`, `GET /v1/catalog?limit=&genre=` | Fictional profiles, genres, onboarding picks | |
| `GET /v1/evidence` | Aggregate offline and latency numbers, labelled by source | Never mixes MovieLens and fixture numbers |
| `GET /v1/metrics` | Aggregate counters and latency percentiles | No identifiers |
| `GET /health/live`, `GET /health/ready` | Process and artifact readiness | See `docs/operations.md` |

## Feed response (abridged)

```json
{
  "mode": "for_you", "k": 10, "dataset": "fixture", "fixture": true,
  "state_version": 3, "trace_id": "9f2c...",
  "backend": "two-tower -> learned ranker (ranker_no_cf)",
  "model_version": {"release_id": "r-fdd5a78f13", "pipeline": "tower -> ranker_no_cf", "...": "..."},
  "fallback": null,
  "candidates": {"two_tower": 100},
  "compare": {"against": "popular", "overlap_at_k": 3, "popular_ids": [...]},
  "items": [{
    "item_id": 1, "rank": 1, "title": "...", "year": 1997, "genres": ["Sci-Fi"],
    "why": "More like Distant Ferry (1976)",
    "sources": {"retrieval": "Two-tower candidate #2 of 100",
                "ranking": "Ordered by the learned ranker (XGBoost)", "because_of": 42},
    "signals": {"tower_rank": 2, "popularity_rank": 61, "recent_genre_affinity": 0.71},
    "compare": {"popular_rank": null}
  }],
  "short": false,
  "timings_ms": {"retrieval": 0.5, "features": 0.4, "ranking": 0.4, "explain": 0.2,
                 "total": 1.6, "serialization": 0.02}
}
```

`fallback` is `{"reason", "message"}` when the popularity list was served instead. The reason
is one of `no_likes`, `model_unavailable`, `timeout` or `model_error`. A fallback is never
presented as a personalized prediction.
