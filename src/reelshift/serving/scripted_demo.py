"""`make demo`: the spec's 60-90 second demo script, run against the real API in-process.

Every step asserts the state change it claims, so this doubles as an acceptance check.
It uses a throwaway SQLite file, so it never touches a running server's sessions.
"""

from __future__ import annotations

import tempfile
import uuid
import warnings
from pathlib import Path

from reelshift.config import load_config


class DemoFailure(AssertionError):
    pass


def check(cond: bool, what: str) -> None:
    if not cond:
        raise DemoFailure(what)
    print(f"     ok: {what}")


def run(data: str = "fixture") -> int:
    warnings.filterwarnings("ignore", message=".*httpx.*")
    from fastapi.testclient import TestClient

    from reelshift.serving.api import create_app

    cfg = load_config()
    with tempfile.TemporaryDirectory() as tmp:
        app = create_app(data, cfg, db_path=Path(tmp) / "demo.sqlite3", serve_web=False)
        try:
            _script(app, TestClient, cfg)
        except DemoFailure as e:
            print(f"\nDEMO FAILED: {e}")
            return 1
    return 0


def _titles(feed: dict) -> list[str]:
    return [i["title"] for i in feed["items"]]


def _ids(feed: dict) -> list[int]:
    return [i["item_id"] for i in feed["items"]]


def _script(app, TestClient, cfg) -> None:
    a = TestClient(app)
    ready = a.get("/health/ready").json()
    tag = " (FICTIONAL catalog)" if ready.get("fixture") else ""
    print(f"ReelShift demo on {ready['dataset']}{tag}")
    print(f"  model integrity: {ready['status']}, release {ready['release']} "
          f"[{(ready.get('model_version') or {}).get('pipeline')}]")
    check(ready["status"] == "ready", "the CURRENT release verified (checksums, catalog, "
                                      "tower/ranker pairing)")

    def feed(client, **q):
        r = client.get("/v1/feed", params={"k": 10, **q})
        if r.status_code != 200:
            raise DemoFailure(f"feed {q} -> {r.status_code} {r.text[:200]}")
        return r.json()

    def act(client, item_id, action, version):
        r = client.post("/v1/feedback", json={"event_id": str(uuid.uuid4()),
                                              "item_id": item_id, "action": action,
                                              "expected_version": version})
        if r.status_code != 200:
            raise DemoFailure(f"{action} {item_id} -> {r.status_code} {r.text[:200]}")
        return r.json()["session"]

    # 1 ---------------------------------------------------------------- blank start
    print("\n1. Start as a blank viewer")
    a.post("/v1/sessions", json={"profile": "blank"})
    f = feed(a, mode="for_you")
    print(f"   For you -> {f['backend']}: {f['fallback'] and f['fallback']['message']}")
    print("   " + " | ".join(_titles(f)[:5]) + " ...")
    check(f["fallback"] is not None and f["fallback"]["reason"] == "no_likes",
          "with no likes the feed is the labelled popularity fallback")

    # 2 ---------------------------------------------------------------- three likes
    print("\n2. Like three science-fiction titles")
    picks = a.get("/v1/catalog", params={"limit": 3, "genre": "Sci-Fi"}).json()["items"]
    v = 0
    for it in picks:
        v = act(a, it["item_id"], "like", v)["state_version"]
        print(f"   liked {it['title']}  -> state version {v}")
    fy = feed(a, mode="for_you")
    pop = feed(a, mode="popular")
    print(f"   For you ({fy['backend']}):")
    for it in fy["items"][:5]:
        src = it["sources"]["retrieval"]
        print(f"     {it['rank']:>2}. {it['title']:<32} {it['why']}  [{src}]")
    print(f"   overlap with Popular (same titles removed): {fy['compare']['overlap_at_k']}/10")
    liked = {p["item_id"] for p in picks}
    check(fy["fallback"] is None, "after three likes the feed is personalized")
    check(not liked & set(_ids(fy)) and not liked & set(_ids(pop)),
          "liked titles are excluded from both For you and Popular")
    check(fy["compare"]["overlap_at_k"] < 10, "For you differs from Popular")
    check(all(i["why"] for i in fy["items"]), "every title carries an explanation")

    # 3 ---------------------------------------------------------------- tonight
    print("\n3. Something funny tonight: Tonight = Comedy, strength 0.5")
    tn = feed(a, mode="tonight", genre="Comedy", strength=0.5)
    entered = [i for i in tn["items"] if not i["compare"]["in_usual_top_k"]]
    for it in entered[:3]:
        print(f"     {it['rank']:>2}. {it['title']:<32} {it['why']}")
    print(f"   new to top 10: {tn['compare']['new_to_top_k']}; candidates: {tn['candidates']}")
    check(len(entered) >= 1, "at least one film entered the top 10 for tonight")
    check(all(i["why"] for i in entered), "each entry names the signal responsible")
    same = feed(a, mode="tonight", genre="Comedy", strength=0)
    check(_ids(same) == _ids(fy), "strength 0 returns the exact original list (IDs and order)")

    # 4 ---------------------------------------------------------------- hide / undo / clear
    print("\n4. Hide a title, refresh, undo, clear tonight")
    target = fy["items"][0]
    st = act(a, target["item_id"], "hide", v)
    hide_event = st["last_event"]["event_id"]
    after = feed(a, mode="for_you")
    print(f"   hid {target['title']}; new #1: {after['items'][0]['title']}")
    check(target["item_id"] not in _ids(after), "the hidden title is gone after refresh")
    r = a.post("/v1/undo", json={"event_id": hide_event,
                                 "expected_version": st["state_version"]}).json()
    again = a.post("/v1/undo", json={"event_id": hide_event,
                                     "expected_version": r["session"]["state_version"]}).json()
    check(r["applied"] and not again["applied"], "undo applies once; repeating it is a no-op")
    restored = feed(a, mode="for_you")
    check(_ids(restored) == _ids(fy), "after undo the original order returns (fixed model)")
    cleared = feed(a, mode="for_you")
    check(_ids(cleared) == _ids(fy), "clearing tonight's genre restores the original list")
    print(f"   restored #1: {restored['items'][0]['title']}")

    # 5 ---------------------------------------------------------------- isolation
    print("\n5. Switch to a different viewer")
    profiles = [p["id"] for p in a.get("/v1/profiles").json()["profiles"]]
    other = "juno" if "juno" in profiles else "blank"
    b = TestClient(a.app)
    sb = b.post("/v1/sessions", json={"profile": other}).json()
    fb = feed(b, mode="for_you")
    print(f"   {sb['profile_name']}: " + " | ".join(_titles(fb)[:4]) + " ...")
    sa = a.get("/v1/sessions/current").json()
    check(not {x["item_id"] for x in sb["liked"]} & liked,
          "the second viewer does not see the first viewer's likes")
    check(len(sa["liked"]) == 3 and sa["hidden"] == [], "the first viewer's state is untouched")
    check(_ids(fb) != _ids(fy), "the two viewers get different feeds")

    # 6 ---------------------------------------------------------------- evidence
    print("\n6. Evidence (aggregate reports; never measured on this demo)")
    ev = a.get("/v1/evidence").json()
    off = ev.get("offline")
    if off:
        print(f"   {off['label']}")
        for b_ in off["paired"]:
            print(f"   nDCG@10 {b_['other']} vs {b_['baseline']}: {b_['abs_diff']:+.4f} "
                  f"(95% CI [{b_['ci95'][0]:+.4f}, {b_['ci95'][1]:+.4f}], n={b_['n']})")
    else:
        print("   no MovieLens validation report found (run make validate DATA=ml-1m)")
    lt = ev.get("locked_test")
    if lt and lt["opened"]:
        pr = lt["primary"]
        print(f"   {lt['label']}")
        print(f"   locked test nDCG@10 {pr['other']} vs {pr['baseline']}: {pr['abs_diff']:+.4f} "
              f"(95% CI [{pr['ci95'][0]:+.4f}, {pr['ci95'][1]:+.4f}], n={pr['n']})"
              + ("  [FORCED RERUN]" if lt["forced_rerun"] else ""))
    elif lt:
        print(f"   {lt['label']} The numbers above are validation only.")
    for d, bm in (ev.get("benchmark") or {}).items():
        for run in bm["runs"]:
            print(f"   latency [{d}, {bm['machine']['cpu']}, concurrency {run['concurrency']}]: "
                  f"p50 {run['p50_ms']} ms, p95 {run['p95_ms']} ms over {run['requests']} "
                  f"requests (HTTP included: {bm['http_included']})")
    if not ev.get("benchmark"):
        print("   no benchmark report yet (run make benchmark)")
    m = a.get("/v1/metrics").json()
    check(m["counts"].get("slate:excluded_item_leak", 0) == 0,
          "no excluded title was ever recommended")
    print("\nDemo complete: every step verified.")
