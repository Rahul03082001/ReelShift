"""`make benchmark`: reproducible HTTP load test of the feed endpoint.

Protocol (fixed, seed 42):
- Start the real server (uvicorn, 1 worker) on a free localhost port, in a child process.
- Create a fixed pool of sessions: 25% cold (blank, popularity fallback) and 75% warm
  (fictional profile or a blank session given five likes through the API).
- Request mix per call: 60% For you, 25% Tonight (random genre, strength 0.5), 15% Popular.
- 50 warm-up requests (not measured), then N measured requests at concurrency 1, then
  again at concurrency 4. Latency is client-side wall time, so HTTP over loopback and JSON
  parsing are included. Server-side stage timings come from each response.
Writes reports/<data>/benchmark.{json,md}. Warns when a run is too small to trust p99.
"""

from __future__ import annotations

import os
import platform
import random
import socket
import subprocess
import sys
import time
import uuid
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import httpx
import numpy as np

from reelshift.config import REPORTS_DIR, load_config, write_json
from reelshift.evaluation.run_baselines import hardware

TARGET = "warm end-to-end p95 < 150 ms for k=10 at concurrency 4 (spec target, not a claim)"


def _free_port() -> int:
    with socket.socket() as s:
        s.bind(("127.0.0.1", 0))
        return s.getsockname()[1]


def _wait_ready(base: str, proc, timeout: float = 180) -> dict:
    deadline = time.time() + timeout
    while time.time() < deadline:
        if proc.poll() is not None:
            raise RuntimeError(f"server exited with code {proc.returncode}")
        try:
            r = httpx.get(base + "/health/ready", timeout=2)
            if r.status_code == 200:
                return r.json()
        except httpx.HTTPError:
            pass
        time.sleep(0.25)
    raise RuntimeError("server did not become ready in time")


def _sessions(base: str, rng: random.Random, n: int, profiles: list[str],
              genres: list[str]) -> list[tuple[httpx.Client, str]]:
    out = []
    picks = httpx.get(base + "/v1/catalog", params={"limit": 60}).json()["items"]
    for i in range(n):
        c = httpx.Client(base_url=base, timeout=30)
        if i % 4 == 0:
            c.post("/v1/sessions", json={"profile": "blank"})
            out.append((c, "cold"))
            continue
        warm_profiles = [p for p in profiles if p != "blank"]
        if warm_profiles and i % 2 == 1:
            c.post("/v1/sessions", json={"profile": rng.choice(warm_profiles)})
        else:
            v = c.post("/v1/sessions", json={"profile": "blank"}).json()["state_version"]
            for it in rng.sample(picks, 5):
                r = c.post("/v1/feedback", json={"event_id": str(uuid.uuid4()),
                                                 "item_id": it["item_id"], "action": "like",
                                                 "expected_version": v})
                v = r.json()["session"]["state_version"]
        out.append((c, "warm"))
    return out


def _plan(rng: random.Random, n: int, n_sessions: int, genres: list[str]) -> list[tuple]:
    plan = []
    for _ in range(n):
        s = rng.randrange(n_sessions)
        u = rng.random()
        if u < 0.60:
            q = {"mode": "for_you", "k": 10}
        elif u < 0.85:
            q = {"mode": "tonight", "k": 10, "genre": rng.choice(genres), "strength": 0.5}
        else:
            q = {"mode": "popular", "k": 10}
        plan.append((s, q))
    return plan


def _one(sessions, s, q):
    client, kind = sessions[s]
    t0 = time.perf_counter()
    try:
        r = client.get("/v1/feed", params=q)
        ms = 1000 * (time.perf_counter() - t0)
        if r.status_code != 200:
            return {"ok": False, "ms": ms, "kind": kind, "mode": q["mode"]}
        body = r.json()
        return {"ok": True, "ms": ms, "kind": kind, "mode": q["mode"],
                "fallback": body["fallback"] and body["fallback"]["reason"],
                "stages": body["timings_ms"], "n": len(body["items"])}
    except httpx.HTTPError:
        return {"ok": False, "ms": 1000 * (time.perf_counter() - t0), "kind": kind,
                "mode": q["mode"]}


def _pct(a, q):
    return round(float(np.percentile(a, q)), 2) if len(a) else None


def _measure(sessions, plan, concurrency: int) -> dict:
    started = time.perf_counter()
    if concurrency == 1:
        res = [_one(sessions, s, q) for s, q in plan]
    else:
        with ThreadPoolExecutor(concurrency) as ex:
            res = list(ex.map(lambda sq: _one(sessions, *sq), plan))
    wall = time.perf_counter() - started
    ok = [r for r in res if r["ok"]]
    lat = [r["ms"] for r in ok]
    warm_pers = [r["ms"] for r in ok if r["kind"] == "warm" and r["mode"] != "popular"]
    stages = {}
    for st in ("retrieval", "features", "ranking", "explain", "serialization", "total"):
        v = [r["stages"][st] for r in ok if st in r["stages"]]
        if v:
            stages[st] = {"p50_ms": _pct(v, 50), "p95_ms": _pct(v, 95)}
    by = {}
    for kind in ("cold", "warm"):
        for mode in ("for_you", "tonight", "popular"):
            v = [r["ms"] for r in ok if r["kind"] == kind and r["mode"] == mode]
            if v:
                by[f"{kind}/{mode}"] = {"n": len(v), "p50_ms": _pct(v, 50),
                                        "p95_ms": _pct(v, 95)}
    return {"concurrency": concurrency, "requests": len(res), "failures": len(res) - len(ok),
            "p50_ms": _pct(lat, 50), "p95_ms": _pct(lat, 95), "p99_ms": _pct(lat, 99),
            "throughput_rps": round(len(res) / wall, 1),
            "warm_personalized": {"n": len(warm_pers), "p50_ms": _pct(warm_pers, 50),
                                  "p95_ms": _pct(warm_pers, 95), "p99_ms": _pct(warm_pers, 99)},
            "fallback_rate": round(sum(1 for r in ok if r["fallback"]) / max(len(ok), 1), 4),
            "fallback_reasons": {k: sum(1 for r in ok if r["fallback"] == k)
                                 for k in {r["fallback"] for r in ok if r["fallback"]}},
            "short_slates": sum(1 for r in ok if r["n"] < 10),
            "by_cohort_mode": by, "server_stages": stages}


def run(data: str, requests: int = 500, warmup: int = 50, sessions: int = 40) -> int:
    cfg = load_config()
    port = _free_port()
    base = f"http://127.0.0.1:{port}"
    db = Path(os.environ.get("TMPDIR", "/tmp")) / f"reelshift-bench-{port}.sqlite3"
    proc = subprocess.Popen([sys.executable, "-m", "reelshift", "serve", "--data", data,
                             "--port", str(port), "--db", str(db)],
                            stdout=subprocess.DEVNULL, stderr=subprocess.PIPE, text=True)
    try:
        t0 = time.perf_counter()
        ready = _wait_ready(base, proc)
        startup_s = round(time.perf_counter() - t0, 2)
        if ready["status"] != "ready":
            print(f"[benchmark] server is {ready['status']}: {ready.get('problems')}")
            return 2
        meta = httpx.get(base + "/v1/profiles").json()
        rng = random.Random(cfg.seed)
        sess = _sessions(base, rng, sessions, [p["id"] for p in meta["profiles"]],
                         meta["genres"])
        first = _one(sess, 1, {"mode": "for_you", "k": 10})   # first personalized request
        for s, q in _plan(rng, warmup, len(sess), meta["genres"]):
            _one(sess, s, q)
        runs = []
        for conc in (1, 4):
            plan = _plan(random.Random(cfg.seed + conc), requests, len(sess), meta["genres"])
            runs.append(_measure(sess, plan, conc))
            r = runs[-1]
            print(f"  concurrency {conc}: {r['requests']} requests, p50 {r['p50_ms']} ms, "
                  f"p95 {r['p95_ms']} ms, p99 {r['p99_ms']} ms, {r['throughput_rps']} req/s, "
                  f"failures {r['failures']}, fallback rate {r['fallback_rate']}")
        server_metrics = httpx.get(base + "/v1/metrics").json()
    finally:
        proc.terminate()
        try:
            proc.wait(timeout=10)
        except subprocess.TimeoutExpired:
            proc.kill()
        for suffix in ("", "-wal", "-shm"):
            Path(str(db) + suffix).unlink(missing_ok=True)
    warnings_ = []
    if requests < 500:
        warnings_.append(f"only {requests} measured requests per run; p99 is unreliable")
    warnings_.append("single machine, loopback HTTP, one uvicorn worker; not a capacity test "
                     "and not comparable to production traffic")
    report = {
        "label": ("FIXTURE (fictional catalog) latency" if ready["fixture"] else
                  f"{data} latency (local, offline-trained models)"),
        "dataset": data, "model_version": ready["model_version"],
        "machine": {**hardware(), "python": platform.python_version(),
                    "torch_threads": cfg.serving["torch_threads"], "uvicorn_workers": 1},
        "http_included": True, "warmup_requests": warmup, "sessions": sessions,
        "session_mix": "25% cold (blank), 75% warm (fictional profile or 5 API likes)",
        "request_mix": "60% for_you, 25% tonight (random genre, a=0.5), 15% popular; k=10",
        "server_startup_s": startup_s,
        "first_personalized_request_ms": round(first["ms"], 2),
        "runs": runs, "target": TARGET,
        "target_met_at_concurrency_4": (runs[1]["warm_personalized"]["p95_ms"] or 1e9) < 150,
        "server_counters": server_metrics["counts"], "warnings": warnings_,
    }
    out = REPORTS_DIR / data
    write_json(out / "benchmark.json", report)
    (out / "benchmark.md").write_text(_markdown(report))
    print(f"  target ({TARGET}): {'met' if report['target_met_at_concurrency_4'] else 'MISSED'}")
    print(f"  report: {out / 'benchmark.md'}")
    return 0 if all(r["failures"] == 0 for r in runs) else 1


def _markdown(r: dict) -> str:
    m = r["machine"]
    L = [f"# Feed latency benchmark: {r['dataset']}", "", f"> **{r['label']}**", "",
         f"- Machine: {m.get('cpu')}, {m['cpu_count']} cores, {m['platform']}, Python "
         f"{m['python']}, torch threads {m['torch_threads']}, uvicorn workers "
         f"{m['uvicorn_workers']}",
         f"- Model: {r['model_version']}",
         f"- HTTP included: **{r['http_included']}** (loopback); warm-up {r['warmup_requests']} "
         f"requests; {r['sessions']} sessions",
         f"- Sessions: {r['session_mix']}", f"- Requests: {r['request_mix']}",
         f"- Server startup (incl. model load and verification): {r['server_startup_s']} s; "
         f"first personalized request: {r['first_personalized_request_ms']} ms", "",
         "| Concurrency | Requests | p50 ms | p95 ms | p99 ms | req/s | Failures | "
         "Fallback rate | Warm personalized p95 ms |",
         "|---:|---:|---:|---:|---:|---:|---:|---:|---:|"]
    for x in r["runs"]:
        L.append(f"| {x['concurrency']} | {x['requests']} | {x['p50_ms']} | {x['p95_ms']} | "
                 f"{x['p99_ms']} | {x['throughput_rps']} | {x['failures']} | "
                 f"{x['fallback_rate']} | {x['warm_personalized']['p95_ms']} |")
    L += ["", "## Server-side stages at concurrency 4 (from response timings)", "",
          "| Stage | p50 ms | p95 ms |", "|---|---:|---:|"]
    for st, v in r["runs"][1]["server_stages"].items():
        L.append(f"| {st} | {v['p50_ms']} | {v['p95_ms']} |")
    L += ["", "## By cohort and mode (concurrency 4)", "", "| Cohort/mode | n | p50 ms | p95 ms |",
          "|---|---:|---:|---:|"]
    for k, v in r["runs"][1]["by_cohort_mode"].items():
        L.append(f"| {k} | {v['n']} | {v['p50_ms']} | {v['p95_ms']} |")
    L += ["", f"Target: {r['target']}. Met: **{r['target_met_at_concurrency_4']}**.", "",
          "Warnings:"] + [f"- {w}" for w in r["warnings"]] + [""]
    return "\n".join(L)
