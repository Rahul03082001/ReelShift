"""Milestone 4: API contract, feedback state machine, Tonight, fallbacks, release integrity."""

from __future__ import annotations

import json
import shutil
import time
import uuid
import warnings

import numpy as np
import pytest

warnings.filterwarnings("ignore", message=".*httpx.*")
from fastapi.testclient import TestClient  # noqa: E402

from reelshift.serving.api import create_app  # noqa: E402
from reelshift.serving.engine import FeedEngine  # noqa: E402
from reelshift.serving.release import (  # noqa: E402
    create_release,
    load_serving,
    promote,
    read_pointer,
    rollback,
)
from reelshift.serving.state import StateError, StateStore  # noqa: E402


@pytest.fixture(scope="module")
def served(demo, trained_models, tmp_path_factory):
    q, root, _ = trained_models
    rel_root = tmp_path_factory.mktemp("releases")
    meta = create_release(demo, q, root / "models", rel_root)
    engine = FeedEngine("fixture", q, prepared=demo, releases_root=rel_root)
    promote(rel_root, meta["release_id"], engine.catalog, demo)
    engine.reload()
    assert engine.status["status"] == "ready"
    return q, engine, rel_root, root


@pytest.fixture()
def client(served, tmp_path):
    q, engine, _, _ = served
    engine.slow_hook = None
    app = create_app("fixture", q, db_path=tmp_path / "s.sqlite3", engine=engine,
                     serve_web=False)
    return TestClient(app)


def start(c, profile="blank"):
    r = c.post("/v1/sessions", json={"profile": profile})
    assert r.status_code == 201, r.text
    return r.json()


def like(c, item, version, action="like", event_id=None):
    return c.post("/v1/feedback", json={"event_id": event_id or str(uuid.uuid4()),
                                        "item_id": item, "action": action,
                                        "expected_version": version})


def ids(feed):
    return [i["item_id"] for i in feed["items"]]


def seeds(c, n=3):
    return [x["item_id"] for x in c.get("/v1/catalog", params={"limit": n,
                                                               "genre": "Sci-Fi"}).json()["items"]]


def warm(c, n=3):
    start(c)
    v = 0
    for i in seeds(c, n):
        v = like(c, i, v).json()["session"]["state_version"]
    return v


# --------------------------------------------------------------------------- health / sessions
def test_health_and_profiles(client):
    assert client.get("/health/live").json() == {"status": "alive"}
    r = client.get("/health/ready").json()
    assert r["status"] == "ready" and r["model_version"]["pipeline"] == "tower -> ranker_no_cf"
    prof = {p["id"] for p in client.get("/v1/profiles").json()["profiles"]}
    assert prof == {"nova", "juno", "blank"}
    assert client.get("/v1/feed").status_code == 401            # no session yet
    assert client.post("/v1/sessions", json={"profile": "user_42"}).status_code == 422


def test_cookie_is_http_only_and_strict(client):
    r = client.post("/v1/sessions", json={"profile": "blank"})
    cookie = r.headers["set-cookie"].lower()
    assert "httponly" in cookie and "samesite=strict" in cookie
    assert r.json()["state_version"] == 0


def test_cross_origin_writes_rejected(client):
    r = client.post("/v1/sessions", json={"profile": "blank"},
                    headers={"Origin": "https://evil.example"})
    assert r.status_code == 403 and r.json()["error"]["code"] == "cross_origin"


# --------------------------------------------------------------------------- feeds
def test_blank_viewer_gets_labelled_fallback(client):
    start(client)
    f = client.get("/v1/feed", params={"mode": "for_you"}).json()
    pop = client.get("/v1/feed", params={"mode": "popular"}).json()
    assert f["fallback"]["reason"] == "no_likes" and ids(f) == ids(pop)
    assert all(i["why"].startswith("Popular pick") for i in f["items"])


def test_personalized_excludes_seen_and_explains(client, served):
    engine = served[1]
    warm(client)
    st = client.get("/v1/sessions/current").json()
    liked = {x["item_id"] for x in st["liked"]}
    f = client.get("/v1/feed", params={"mode": "for_you", "k": 10}).json()
    pop = client.get("/v1/feed", params={"mode": "popular", "k": 10}).json()
    assert f["fallback"] is None and len(f["items"]) == 10
    assert not liked & set(ids(f)) and not liked & set(ids(pop))
    assert all(np.isfinite(i["score"]) for i in f["items"])
    for it in f["items"]:
        b = it["sources"]["because_of"]
        assert (b is None) == it["why"].startswith("Fits your likes")
        if b is not None:
            assert b in liked and engine.catalog.title(engine.catalog.idx(b)) in it["why"]
    again = client.get("/v1/feed", params={"mode": "for_you", "k": 10}).json()
    assert [i["why"] for i in again["items"]] == [i["why"] for i in f["items"]]   # stable
    assert f["compare"]["overlap_at_k"] == len(set(ids(f)) & set(ids(pop)))


@pytest.mark.parametrize("query,code", [
    ({"k": 0}, "bad_k"), ({"k": 51}, "bad_k"), ({"mode": "trending"}, "unknown_mode"),
    ({"mode": "tonight"}, "genre_required"), ({"mode": "tonight", "genre": "Polka"},
                                              "unknown_genre"),
    ({"mode": "tonight", "genre": "Comedy", "strength": 1.5}, "bad_strength"),
    ({"mode": "tonight", "genre": "Comedy", "strength": "nan"}, "bad_strength"),
    ({"mode": "for_you", "genre": "Comedy"}, "tonight_only")])
def test_feed_validation(client, query, code):
    start(client)
    r = client.get("/v1/feed", params=query)
    assert r.status_code == 422 and r.json()["error"]["code"] == code


def test_tonight_zero_strength_is_exact_and_positive_strength_reranks(client):
    warm(client)
    fy = client.get("/v1/feed", params={"mode": "for_you", "k": 10}).json()
    zero = client.get("/v1/feed", params={"mode": "tonight", "genre": "Comedy",
                                          "strength": 0}).json()
    assert ids(zero) == ids(fy)
    t = client.get("/v1/feed", params={"mode": "tonight", "genre": "Comedy",
                                       "strength": 0.5}).json()
    assert ids(t) != ids(fy) and t["compare"]["new_to_top_k"] >= 1
    assert sum(i["genre_match"] for i in t["items"]) >= sum(
        "Comedy" in i["genres"] for i in fy["items"])
    full = client.get("/v1/feed", params={"mode": "tonight", "genre": "Comedy",
                                          "strength": 1}).json()
    assert all(i["genre_match"] for i in full["items"])
    # Tonight never writes state
    assert client.get("/v1/sessions/current").json()["state_version"] == 3


# --------------------------------------------------------------------------- feedback
def test_feedback_idempotency_conflicts_and_stale_versions(client):
    start(client)
    a, b = seeds(client, 2)
    eid = str(uuid.uuid4())
    r1 = like(client, a, 0, event_id=eid)
    r2 = like(client, a, 0, event_id=eid)                     # retry, same body
    assert r1.json()["applied"] and not r2.json()["applied"]
    assert r2.json()["session"]["state_version"] == 1
    assert len(r2.json()["session"]["liked"]) == 1
    r3 = like(client, b, 1, event_id=eid)                     # same ID, different body
    assert r3.status_code == 409 and r3.json()["error"]["code"] == "event_conflict"
    r4 = like(client, b, 0)                                   # stale version
    assert r4.status_code == 409 and r4.json()["error"]["code"] == "stale_state"
    assert like(client, a, 1).json()["error"]["code"] == "already_acted"
    assert like(client, 999999, 1).json()["error"]["code"] == "unknown_item"
    assert client.post("/v1/feedback", json={"event_id": "x", "item_id": a, "action": "save",
                                             "expected_version": 1}).status_code == 422


def test_undo_latest_only_idempotent_and_restores_order(client):
    v = warm(client)
    before = ids(client.get("/v1/feed", params={"mode": "for_you"}).json())
    hid = before[0]
    s = like(client, hid, v, action="hide").json()["session"]
    hide_id = s["last_event"]["event_id"]
    after = ids(client.get("/v1/feed", params={"mode": "for_you"}).json())
    assert hid not in after
    s2 = like(client, after[0], s["state_version"]).json()["session"]
    r = client.post("/v1/undo", json={"event_id": hide_id,
                                      "expected_version": s2["state_version"]})
    assert r.status_code == 409 and r.json()["error"]["code"] == "not_latest"
    for ev in (s2["last_event"]["event_id"], hide_id):
        cur = client.get("/v1/sessions/current").json()["state_version"]
        assert client.post("/v1/undo", json={"event_id": ev,
                                             "expected_version": cur}).json()["applied"]
    cur = client.get("/v1/sessions/current").json()["state_version"]
    again = client.post("/v1/undo", json={"event_id": hide_id, "expected_version": cur})
    assert again.status_code == 200 and not again.json()["applied"]
    assert ids(client.get("/v1/feed", params={"mode": "for_you"}).json()) == before


def test_reset_and_isolation(client):
    warm(client)
    other = TestClient(client.app)
    start(other, "juno")
    a = client.get("/v1/sessions/current").json()
    b = other.get("/v1/sessions/current").json()
    assert {x["item_id"] for x in a["liked"]}.isdisjoint({x["item_id"] for x in b["liked"]})
    cur = b["state_version"]
    item = ids(client.get("/v1/feed").json())[0]
    like(other, item, cur, action="hide")
    assert client.get("/v1/sessions/current").json()["hidden"] == []
    assert client.delete("/v1/sessions/current").json() == {"deleted": True}
    assert client.get("/v1/sessions/current").status_code == 401
    assert other.get("/v1/sessions/current").status_code == 200


def test_session_expiry_and_hashed_tokens(tmp_path):
    now = [1000.0]
    st = StateStore(tmp_path / "x.sqlite3", 60, {"blank": []}, clock=lambda: now[0])
    token, _ = st.create("blank")
    assert st.get(token).version == 0
    assert token not in (tmp_path / "x.sqlite3").read_bytes().decode("latin-1")
    now[0] += 61
    with pytest.raises(StateError) as e:
        st.get(token)
    assert e.value.code == "session_expired"


# --------------------------------------------------------------------------- robustness
def test_timeout_and_error_fall_back_to_popularity(client, served):
    engine = served[1]
    warm(client)
    engine.slow_hook = lambda: time.sleep(engine.sv["timeout_ms"] / 1000 + 0.3)
    f = client.get("/v1/feed", params={"mode": "for_you"}).json()
    assert f["fallback"]["reason"] == "timeout" and len(f["items"]) == 10

    def boom():
        raise RuntimeError("index missing")
    engine.slow_hook = boom
    f = client.get("/v1/feed", params={"mode": "for_you"}).json()
    assert f["fallback"]["reason"] == "model_error"
    engine.slow_hook = None
    m = client.get("/v1/metrics").json()
    assert m["counts"]["fallback:timeout"] == 1 and m["counts"]["fallback:model_error"] == 1
    assert m["counts"].get("slate:excluded_item_leak", 0) == 0
    assert "rs_session" not in json.dumps(m)


def test_bad_release_falls_back_to_previous_then_recovers(demo, served, tmp_path):
    q, engine, rel_root, root = served
    good = read_pointer(rel_root, "CURRENT")
    # an intentional bad update: a second release whose ranker file is corrupted
    bad = rel_root / "r-badupdate1"
    shutil.copytree(rel_root / good, bad)
    meta = json.loads((bad / "release.json").read_text())
    meta["release_id"] = "r-badupdate1"
    (bad / "release.json").write_text(json.dumps(meta))
    f = bad / "ranker" / "ranker.json"
    f.write_text(f.read_text().replace("1", "7", 3))
    with pytest.raises(Exception, match="checksums"):
        promote(rel_root, "r-badupdate1", engine.catalog, demo)   # refused up front
    # force it live anyway, as a broken deploy would
    (rel_root / "PREVIOUS").write_text(good + "\n")
    (rel_root / "CURRENT").write_text("r-badupdate1\n")
    status = engine.reload()
    assert status["status"] == "degraded" and status["release"] == good
    assert "checksums" in " ".join(status["problems"])
    app = create_app("fixture", q, db_path=tmp_path / "s.sqlite3", engine=engine,
                     serve_web=False)
    c = TestClient(app)
    assert c.get("/health/ready").json()["status"] == "degraded"
    warm(c)
    assert c.get("/v1/feed").json()["fallback"] is None        # still personalized
    # recovery
    rollback(rel_root, engine.catalog, demo)
    assert engine.reload()["status"] == "ready"
    assert read_pointer(rel_root, "CURRENT") == good
    shutil.rmtree(bad)


def test_no_release_means_popularity_only(demo, served, tmp_path):
    q = served[0]
    rel, status = load_serving(tmp_path / "empty", served[1].catalog, demo)
    assert rel is None and status["status"] == "degraded"
    eng = FeedEngine("fixture", q, prepared=demo, releases_root=tmp_path / "empty")
    c = TestClient(create_app("fixture", q, db_path=tmp_path / "s.sqlite3", engine=eng,
                              serve_web=False))
    warm(c)
    f = c.get("/v1/feed").json()
    assert f["fallback"]["reason"] == "model_unavailable" and len(f["items"]) == 10
    assert f["model_version"] is None
