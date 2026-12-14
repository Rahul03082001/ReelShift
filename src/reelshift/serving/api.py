"""ReelShift demo API (FastAPI). Training never runs in this process.

Sessions are anonymous, fictional and isolated: a visitor can start from a fictional profile
or blank, never from a MovieLens user. The session token lives in an HTTP-only, SameSite
cookie; writes also require a same-origin `Origin` header when the browser sends one.
Monitoring is aggregate only: no session tokens, item histories or user IDs in metrics/logs.
"""

from __future__ import annotations

import json
import logging
import math
import time
from collections import Counter, deque
from pathlib import Path
from typing import Literal
from urllib.parse import urlparse

import numpy as np
from fastapi import FastAPI, Query, Request, Response
from fastapi.responses import JSONResponse
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel, Field

from reelshift.config import LOCAL_DIR, REPORTS_DIR, Config, load_config
from reelshift.data.movielens import DataError
from reelshift.serving.engine import FeedEngine
from reelshift.serving.state import StateError, StateStore

COOKIE = "rs_session"
ROOT = Path(__file__).resolve().parents[3]
WEB_DIST = ROOT / "web" / "dist"


class SessionIn(BaseModel):
    profile: str = Field("blank", max_length=32)


class FeedbackIn(BaseModel):
    event_id: str = Field(..., min_length=8, max_length=64, pattern=r"^[A-Za-z0-9-]+$")
    request_id: str | None = Field(None, max_length=64)
    item_id: int
    action: Literal["like", "hide"]
    expected_version: int = Field(..., ge=0)


class UndoIn(BaseModel):
    event_id: str = Field(..., min_length=8, max_length=64, pattern=r"^[A-Za-z0-9-]+$")
    expected_version: int = Field(..., ge=0)


class Metrics:
    """Aggregate counters only. No tokens, histories or per-user labels."""

    def __init__(self):
        self.counts: Counter = Counter()
        self.latency = {m: deque(maxlen=2000) for m in ("popular", "for_you", "tonight")}

    def snapshot(self) -> dict:
        lat = {}
        for m, d in self.latency.items():
            if d:
                a = np.asarray(d)
                lat[m] = {"n": int(a.size), "p50_ms": round(float(np.percentile(a, 50)), 2),
                          "p95_ms": round(float(np.percentile(a, 95)), 2)}
        feeds = sum(v for k, v in self.counts.items() if k.startswith("feed:"))
        fb = sum(v for k, v in self.counts.items() if k.startswith("fallback:"))
        return {"counts": dict(sorted(self.counts.items())), "latency_ms": lat,
                "fallback_rate": round(fb / feeds, 4) if feeds else None}


def _session_view(engine: FeedEngine, st) -> dict:
    name = lambda i: engine.catalog.title(engine.catalog.idx(i))  # noqa: E731
    return {"profile": st.profile, "profile_name": engine.profiles[st.profile]["name"],
            "state_version": st.version,
            "liked": [{"item_id": i, "title": name(i)} for i in reversed(st.liked)],
            "hidden": [{"item_id": i, "title": name(i)} for i in reversed(st.hidden)],
            "last_event": st.last_event}


def _evidence(dataset: str) -> dict:
    """Aggregate, labelled numbers from committed reports. Never mixes sources."""
    out: dict = {"serving_dataset": dataset}
    v = REPORTS_DIR / "ml-1m" / "validation_C.json"
    if v.is_file():
        r = json.loads(v.read_text())
        keep = ["popularity", "itemcf", "tower", "ranker", "ranker_no_cf"]
        out["offline"] = {
            "label": "MovieLens 1M, offline validation window C (predicts future 4-5 star "
                     "ratings; not clicks or views). Not measured on this demo.",
            "decisions": r["protocol"]["decisions"],
            "leaderboard": {m: {k: r["leaderboard"][m][k] for k in
                                ("ndcg@10", "recall@100", "hit@10", "coverage@10")}
                            for m in keep if m in r["leaderboard"]},
            "paired": [b for b in r["paired_bootstrap"] if (b["baseline"], b["other"]) in {
                ("popularity", "ranker"), ("itemcf", "ranker"), ("popularity", "ranker_no_cf"),
                ("tower", "ranker")}],
            "selection": r["selection"]["recommended"],
            "source": "reports/ml-1m/validation_C.md"}
    # Locked test (window D): MovieLens only, shown only once it has actually been run.
    d = REPORTS_DIR / "ml-1m" / "final_test_D.json"
    if d.is_file():
        r = json.loads(d.read_text())
        out["locked_test"] = {
            "opened": True,
            "label": "MovieLens 1M, locked test window D, evaluated once with the pipeline "
                     "frozen before it was opened (offline; not clicks or views).",
            "forced_rerun": r["forced_rerun"], "opened_utc": r["attempt"]["opened_utc"],
            "champion": r["champion"], "decisions": r["protocol"]["decisions"],
            "primary": r["primary"],
            "leaderboard": {m: {k: r["leaderboard"][m][k] for k in
                                ("ndcg@10", "recall@100", "hit@10", "coverage@10")}
                            for m in ("popularity", "itemcf", "tower", r["champion"])
                            if m in r["leaderboard"]},
            "source": "reports/ml-1m/final_test_D.md"}
    elif v.is_file():
        out["locked_test"] = {"opened": False,
                              "label": "The locked test window D has not been opened."}
    for d in dict.fromkeys([dataset, "ml-1m"]):
        b = REPORTS_DIR / d / "benchmark.json"
        if b.is_file():
            out.setdefault("benchmark", {})[d] = {
                k: v for k, v in json.loads(b.read_text()).items()
                if k in ("label", "machine", "runs", "model_version", "http_included",
                         "warnings", "target")}
    return out


def create_app(data: str = "fixture", cfg: Config | None = None, db_path: Path | str | None
               = None, engine: FeedEngine | None = None, serve_web: bool = True) -> FastAPI:
    cfg = cfg or load_config()
    app = FastAPI(title="ReelShift demo API", version="1", docs_url="/api/docs",
                  redoc_url=None, openapi_url="/api/openapi.json")
    metrics = Metrics()
    log = logging.getLogger("reelshift.serve")
    try:
        eng = engine or FeedEngine(data, cfg)
        startup_error = None
    except DataError as e:
        eng, startup_error = None, str(e)
    store = None
    if eng is not None:
        db = db_path or (LOCAL_DIR / eng.dataset / "serving" / "state.sqlite3")
        store = StateStore(db, float(cfg.serving["session_ttl_minutes"]) * 60,
                           eng.profile_likes)
    app.state.engine, app.state.store, app.state.metrics = eng, store, metrics

    def fail(status: int, code: str, message: str) -> JSONResponse:
        return JSONResponse({"error": {"code": code, "message": message}}, status_code=status)

    @app.exception_handler(StateError)
    async def _state_error(request: Request, e: StateError):
        metrics.counts[f"client_error:{e.code}"] += 1
        return fail(e.status, e.code, e.message)

    @app.middleware("http")
    async def guard(request: Request, call_next):
        if request.method in ("POST", "DELETE", "PUT", "PATCH"):
            origin = request.headers.get("origin")
            if origin and urlparse(origin).netloc != request.headers.get("host"):
                metrics.counts["rejected:cross_origin"] += 1
                return fail(403, "cross_origin", "Writes must come from this site.")
        if request.url.path.startswith("/v1/") and eng is None:
            return fail(503, "not_ready", f"Service not ready: {startup_error}")
        try:
            return await call_next(request)
        except Exception:  # noqa: BLE001 - counted; details stay in the local log
            metrics.counts["server_error"] += 1
            log.exception("unhandled error on %s", request.url.path)
            return fail(500, "server_error", "Something went wrong. Try again.")

    def set_cookie(resp: Response, token: str):
        resp.set_cookie(COOKIE, token, httponly=True, samesite="strict", path="/",
                        max_age=int(float(cfg.serving["session_ttl_minutes"]) * 60))

    # ------------------------------------------------------------------ health
    @app.get("/health/live")
    def live():
        return {"status": "alive"}

    @app.get("/health/ready")
    def ready():
        if eng is None:
            return JSONResponse({"status": "not_ready", "reason": startup_error},
                                status_code=503)
        return {**eng.status, "dataset": eng.dataset, "fixture": eng.p.is_fixture,
                "model_version": eng.model_version()}

    # ------------------------------------------------------------------ catalog / profiles
    @app.get("/v1/profiles")
    def profiles():
        return {"profiles": [{"id": k, "name": v["name"], "blurb": v["blurb"]}
                             for k, v in eng.profiles.items()],
                "genres": eng.catalog.genre_vocab, "dataset": eng.dataset,
                "fixture": eng.p.is_fixture}

    @app.get("/v1/catalog")
    def catalog(limit: int = Query(None, ge=1, le=200), genre: str | None = None):
        n = limit or int(cfg.serving["onboarding_items"])
        return {"items": eng.onboarding(n, genre)}

    # ------------------------------------------------------------------ sessions
    @app.post("/v1/sessions", status_code=201)
    def create_session(body: SessionIn, response: Response):
        token, st = store.create(body.profile)
        set_cookie(response, token)
        metrics.counts[f"session:{body.profile}"] += 1
        return _session_view(eng, st)

    @app.get("/v1/sessions/current")
    def current(request: Request):
        return _session_view(eng, store.get(request.cookies.get(COOKIE)))

    @app.delete("/v1/sessions/current")
    def delete_session(request: Request, response: Response):
        store.delete(request.cookies.get(COOKIE))
        response.delete_cookie(COOKIE, path="/")
        return {"deleted": True}

    # ------------------------------------------------------------------ feed
    @app.get("/v1/feed")
    def feed(request: Request, mode: str = "for_you", k: int = 10, genre: str | None = None,
             strength: float | None = None):
        if strength is not None and not math.isfinite(strength):
            raise StateError(422, "bad_strength", "strength must be a number in [0, 1]")
        st = store.get(request.cookies.get(COOKIE))
        out = eng.feed(st, mode, k, genre, strength)
        t0 = time.perf_counter()
        body = json.dumps(out)
        out["timings_ms"]["serialization"] = round(1000 * (time.perf_counter() - t0), 3)
        body = json.dumps(out)
        metrics.counts[f"feed:{mode}"] += 1
        if out["fallback"]:
            metrics.counts[f"fallback:{out['fallback']['reason']}"] += 1
        if not out["items"]:
            metrics.counts["slate:empty"] += 1
        elif out["short"]:
            metrics.counts["slate:short"] += 1
        excluded = set(st.liked) | set(st.hidden)
        if any(it["item_id"] in excluded for it in out["items"]):
            metrics.counts["slate:excluded_item_leak"] += 1     # must stay zero
        metrics.latency[mode].append(out["timings_ms"]["total"])
        log.info(json.dumps({"route": "feed", "mode": mode, "trace_id": out["trace_id"],
                             "fallback": out["fallback"] and out["fallback"]["reason"],
                             "timings_ms": out["timings_ms"]}))
        return Response(body, media_type="application/json")

    # ------------------------------------------------------------------ feedback
    @app.post("/v1/feedback")
    def feedback(body: FeedbackIn, request: Request):
        st, applied = store.feedback(request.cookies.get(COOKIE), body.event_id, body.action,
                                     body.item_id, body.request_id, body.expected_version,
                                     eng.valid_item)
        metrics.counts[f"feedback:{body.action}:{'applied' if applied else 'replayed'}"] += 1
        return {"applied": applied, "session": _session_view(eng, st)}

    @app.post("/v1/undo")
    def undo(body: UndoIn, request: Request):
        st, applied = store.undo(request.cookies.get(COOKIE), body.event_id,
                                 body.expected_version)
        metrics.counts[f"undo:{'applied' if applied else 'replayed'}"] += 1
        return {"applied": applied, "session": _session_view(eng, st)}

    # ------------------------------------------------------------------ evidence / metrics
    @app.get("/v1/evidence")
    def evidence():
        return _evidence(eng.dataset)

    @app.get("/v1/metrics")
    def get_metrics():
        return metrics.snapshot()

    if serve_web and (WEB_DIST / "index.html").is_file():
        app.mount("/", StaticFiles(directory=WEB_DIST, html=True), name="web")
    return app
