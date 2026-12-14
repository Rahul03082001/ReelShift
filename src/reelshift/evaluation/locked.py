"""Milestone 5: freeze the pipeline chosen on C, then evaluate the locked window D once.

`freeze` copies every model the locked test will score into `local/<data>/frozen/models/`,
checksums them, and writes a manifest. The manifest locks the data hash, config, code
revision, champion, comparators and planned comparisons before D is read. It refuses unless
the window-C selection it freezes was produced by this exact code, config and data.

`final_test` refuses without explicit confirmation, refuses if anything differs from the
manifest, and refuses a second run. The attempt is recorded *before* window D is built, so
a crash still counts as an opened test. A rerun needs a written reason and is labelled as
a forced rerun everywhere it is reported.
"""

from __future__ import annotations

import json
import shutil
import time
from datetime import UTC, datetime
from pathlib import Path

from reelshift.config import (
    LOCAL_DIR,
    REPORTS_DIR,
    Config,
    code_revision,
    seed_everything,
    sha256_bytes,
    sha256_file,
    write_json,
)
from reelshift.data.prepare import Prepared
from reelshift.evaluation.examples import build_decisions
from reelshift.evaluation.run_baselines import (
    _evaluate,
    _slice_bootstrap,
    _slices,
    _summary,
    hand_check,
    hardware,
)
from reelshift.evaluation.run_retrieval import _boot
from reelshift.evaluation.run_validation import (
    _win_loss,
    build_systems,
    check_recall_invariance,
    taste_shift_slices,
)
from reelshift.retrieval.train import models_dir

# Every system the locked test scores, simplest first. Declared before D is opened.
COMPARATORS = ["popularity", "content", "itemcf", "hybrid", "tower_long_only", "tower",
               "fused", "pool_popularity", "pool_rrf", "ranker_no_cf", "ranker_no_recent",
               "ranker"]
PRIMARY_METRIC = "ndcg@10"


class LockedTestError(RuntimeError):
    """A refusal: nothing in window D was read."""


def frozen_dir(dataset: str, local_root: Path | None = None) -> Path:
    return (local_root or LOCAL_DIR) / dataset / "frozen"


def _attempts(fdir: Path) -> list[dict]:
    f = fdir / "final_test_attempts.json"
    return json.loads(f.read_text()) if f.is_file() else []


def _write_attempts(fdir: Path, attempts: list[dict]) -> None:
    write_json(fdir / "final_test_attempts.json", attempts)


def _now() -> str:
    return datetime.now(UTC).replace(microsecond=0).isoformat()


def _planned(champion: str) -> list[list[str]]:
    """Primary comparison first: the champion against the strongest simple baseline."""
    pairs = [("popularity", champion), ("itemcf", champion), ("tower", champion),
             ("fused", champion), ("hybrid", champion), ("ranker_no_cf", "ranker"),
             ("ranker_no_recent", "ranker"), ("tower_long_only", "tower"),
             ("popularity", "itemcf"), ("popularity", "tower")]
    seen, out = set(), []
    for a, b in pairs:
        if a != b and (a, b) not in seen:
            seen.add((a, b))
            out.append([a, b])
    return out


def _model_variants(cfg: Config) -> list[str]:
    return ["tower", "tower_long_only", *cfg.ranker["variants"]]


def _served_release(dataset: str, local_root: Path | None) -> dict | None:
    root = (local_root or LOCAL_DIR) / dataset / "releases"
    cur = root / "CURRENT"
    if not cur.is_file():
        return None
    rid = cur.read_text().strip()
    meta = json.loads((root / rid / "release.json").read_text())
    return {"release_id": rid, "pipeline": meta["pipeline"],
            "ranker_variant": meta["ranker_variant"],
            "tower_bundle": meta["tower_bundle_id"], "ranker_bundle": meta["ranker_bundle_id"]}


def _systems(p: Prepared, cfg: Config, root: Path, declared: list[str]):
    """Load every comparator from `root`, in the declared order; refuse any drift."""
    catalog, models, rankers = build_systems(p, cfg, root, extended=True)
    if set(models) != set(declared):
        raise LockedTestError(f"systems {sorted(models)} differ from the declared "
                              f"comparators {sorted(declared)}")
    return catalog, {k: models[k] for k in declared}, rankers


def freeze(p: Prepared, cfg: Config, reports_dir: Path | None = None,
           models_root: Path | None = None, local_root: Path | None = None,
           force: bool = False) -> dict:
    fdir = frozen_dir(p.dataset_id, local_root)
    if _attempts(fdir):
        raise LockedTestError("the locked test has already been opened for this freeze; "
                              "the frozen manifest can no longer change")
    if (fdir / "manifest.json").is_file() and not force:
        m = json.loads((fdir / "manifest.json").read_text())
        raise LockedTestError(f"already frozen at {m['frozen_utc']} (champion "
                              f"{m['champion']}). Re-freezing is allowed only before the "
                              "locked test: pass --force (make freeze FORCE=1)")
    rdir = (reports_dir or REPORTS_DIR) / p.dataset_id
    vpath = rdir / "validation_C.json"
    if not vpath.is_file():
        raise LockedTestError(f"no window-C selection at {vpath}: run make validate first")
    val = json.loads(vpath.read_text())
    rev, digest, data_hash = code_revision(), cfg.digest(), p.manifest["input_events_sha256"]
    problems = []
    if val["code_revision"] != rev:
        problems.append(f"validation_C was produced by code {val['code_revision']}, the "
                        f"current code is {rev}")
    if val["config_digest"] != digest:
        problems.append(f"validation_C used config {val['config_digest']}, current {digest}")
    if val["data"]["input_events_sha256"] != data_hash:
        problems.append("validation_C was computed on different prepared data")
    if val.get("locked_test_opened"):
        problems.append("validation_C claims the locked test was opened")
    if problems:
        raise LockedTestError("; ".join(problems) + ". Re-run make validate so the choice "
                              "being frozen was made by this exact code, config and data")
    champion = val["selection"]["recommended"]
    if champion not in COMPARATORS:
        raise LockedTestError(f"champion {champion!r} is not a declared comparator")

    root = models_root or models_dir(p.dataset_id)
    tmp = fdir.with_name("frozen.tmp")
    shutil.rmtree(tmp, ignore_errors=True)
    for v in _model_variants(cfg):
        if not (root / v).is_dir():
            raise LockedTestError(f"model {v} missing under {root}: run make train and "
                                  "make ranker")
        shutil.copytree(root / v, tmp / "models" / v)
    files = {str(f.relative_to(tmp)): sha256_file(f)
             for f in sorted((tmp / "models").rglob("*")) if f.is_file()}
    # Load everything once from the frozen copy: checksums, catalog, tower/ranker pairing.
    _, models, rankers = _systems(p, cfg, tmp / "models", COMPARATORS)

    served = _served_release(p.dataset_id, local_root)
    frozen_ids = {"tower": rankers["ranker"][3].tower.bundle.meta["bundle_id"],
                  **{n: m["bundle_id"] for n, (_, _, m, _) in rankers.items()}}
    manifest = {
        "label": ("FIXTURE (synthetic) - protocol check only, NOT a research result"
                  if p.is_fixture else "MovieLens 1M - frozen before the locked test"),
        "dataset": p.dataset_id,
        "frozen_utc": _now(),
        "code_revision": rev,
        "config_digest": digest,
        "config": cfg.raw,
        "seed": cfg.seed,
        "data": {"input_events_sha256": data_hash,
                 "source_sha256": p.manifest.get("source_sha256"),
                 "cutoffs_utc": p.manifest.get("cutoffs_utc"),
                 "windows": {w: {k: v[k] for k in ("events", "users", "items", "first_utc",
                                                   "last_utc") if k in v}
                             for w, v in p.manifest.get("windows", {}).items()}},
        "selection": {"source": "reports/" + p.dataset_id + "/validation_C.json",
                      "source_sha256": sha256_file(vpath),
                      "rule": val["selection"]["rule"],
                      "best_on_C": val["selection"]["best_on_C"],
                      "reason": val["selection"]["reason"]},
        "champion": champion,
        "champion_C": val["leaderboard"][champion],
        "comparators": COMPARATORS,
        "primary": {"metric": PRIMARY_METRIC, "baseline": "popularity", "other": champion,
                    "why_popularity": "strongest simple baseline on C (validation_C.json)",
                    "uncertainty": f"paired bootstrap over viewers, "
                                   f"{cfg.bootstrap_resamples} resamples, seed {cfg.seed}"},
        "planned_comparisons": _planned(champion),
        "slices": ["prior likes 0 / 1-4 / 5-19 / 20+",
                   "taste shift (threshold from B, frozen with the ranker)"],
        "protocol": {"window": "D", "candidate_budget": cfg.budget, "k": cfg.k,
                     "positive_threshold": cfg.positive_threshold,
                     "horizon_groups": cfg.horizon_groups, "tuning_on_D": "none",
                     "reruns": "refused; a forced rerun needs a written reason and is "
                               "reported as such"},
        "bundles": frozen_ids,
        "served_release": served,
        "served_matches_champion": (served is not None
                                    and served["ranker_variant"] == champion
                                    and served["ranker_bundle"] == frozen_ids.get(champion)
                                    and served["tower_bundle"] == frozen_ids["tower"]),
        "files": files,
    }
    write_json(tmp / "manifest.json", manifest)
    if fdir.exists():
        shutil.rmtree(fdir)
    tmp.rename(fdir)
    sha = sha256_file(fdir / "manifest.json")
    public = {k: v for k, v in manifest.items() if k != "files"}
    public["files_sha256"] = sha256_bytes(json.dumps(files, sort_keys=True).encode())
    public["manifest_sha256"] = sha
    write_json(rdir / "frozen_manifest.json", public)
    return {**manifest, "manifest_sha256": sha, "path": str(fdir)}


def verify_frozen(p: Prepared, cfg: Config, fdir: Path) -> dict:
    """Everything that must match before window D may be read. Raises on any mismatch."""
    mpath = fdir / "manifest.json"
    if not mpath.is_file():
        raise LockedTestError("nothing is frozen: run make freeze first")
    m = json.loads(mpath.read_text())
    problems = []
    if m["data"]["input_events_sha256"] != p.manifest["input_events_sha256"]:
        problems.append("prepared data differs from the frozen data hash")
    if m["config_digest"] != cfg.digest():
        problems.append(f"config changed since freeze ({m['config_digest']} -> "
                        f"{cfg.digest()})")
    if m["code_revision"] != code_revision():
        problems.append(f"code changed since freeze ({m['code_revision']} -> "
                        f"{code_revision()})")
    for rel, sha in m["files"].items():
        f = fdir / rel
        if not f.is_file():
            problems.append(f"frozen file missing: {rel}")
        elif sha256_file(f) != sha:
            problems.append(f"frozen file changed: {rel}")
    extra = {str(f.relative_to(fdir)) for f in (fdir / "models").rglob("*") if f.is_file()}
    if extra - set(m["files"]):
        problems.append(f"unexpected files in the frozen models: {sorted(extra - set(m['files']))}")
    if problems:
        raise LockedTestError("refusing to open window D: " + "; ".join(problems))
    return {**m, "manifest_sha256": sha256_file(mpath)}


def final_test(p: Prepared, cfg: Config, confirm: bool, force_reason: str | None = None,
               reports_dir: Path | None = None, local_root: Path | None = None) -> dict:
    if not confirm:
        raise LockedTestError("the locked test runs once and needs explicit confirmation: "
                              "make final-test DATA=<data> CONFIRM=1")
    fdir = frozen_dir(p.dataset_id, local_root)
    attempts = _attempts(fdir)
    if attempts and not (force_reason and force_reason.strip()):
        a = attempts[0]
        raise LockedTestError(f"the locked test was already opened at {a['opened_utc']} "
                              f"(attempt 1, status {a['status']}). It must not be rerun. "
                              "A forced rerun needs FORCE_RERUN='<reason>' and is reported "
                              "as a forced rerun")
    m = verify_frozen(p, cfg, fdir)

    attempt = {"attempt": len(attempts) + 1, "opened_utc": _now(), "status": "opened",
               "manifest_sha256": m["manifest_sha256"], "code_revision": m["code_revision"],
               "forced_rerun_reason": force_reason.strip() if attempts else None}
    attempts.append(attempt)
    _write_attempts(fdir, attempts)              # recorded before D is read

    started = time.perf_counter()
    seeds = seed_everything(cfg.seed)
    catalog, models, rankers = _systems(p, cfg, fdir / "models", m["comparators"])
    ds = build_decisions(p, catalog, cfg, "D", allow_locked=True)
    ev = ds.evaluable
    per, slates, records, timing, head, dmeta = _evaluate(models, ev, catalog, cfg, True)
    check_recall_invariance(per)
    leaderboard = _summary(per, slates, catalog, head, timing, len(ev))
    champion = m["champion"]
    paired = [_boot(per, a, b, cfg) for a, b in m["planned_comparisons"]]
    pairs_slice = [(a, b) for a, b in m["planned_comparisons"][:3]]
    report = {
        "label": ("FIXTURE (synthetic) - protocol check only, NOT a research result"
                  if p.is_fixture else "MovieLens 1M - LOCKED TEST window D (offline, "
                  "predictive; evaluated once)"),
        "dataset": p.dataset_id, "window": "D", "locked_test_opened": True,
        "attempt": attempt,
        "forced_rerun": attempt["forced_rerun_reason"] is not None,
        "frozen": {"manifest_sha256": m["manifest_sha256"], "frozen_utc": m["frozen_utc"],
                   "code_revision": m["code_revision"], "config_digest": m["config_digest"],
                   "bundles": m["bundles"]},
        "champion": champion,
        "seeds": seeds, "hardware": hardware(), "metric_hand_check": hand_check(),
        "data": {"input_events_sha256": p.manifest["input_events_sha256"],
                 "cutoffs_utc": p.manifest.get("cutoffs_utc"),
                 "catalog_size": catalog.n_items},
        "counts": {**{k: ds.log[k] for k in ("window_users", "primary_decisions",
                                             "evaluable_decisions",
                                             "primary_zero_eligible_targets",
                                             "cold_decisions", "targets_total")},
                   "evaluable_by_prior_positives": ds.log["evaluable_by_prior_positives"],
                   "cold_evaluable": len(ds.cold_evaluable)},
        "protocol": {"candidate_budget": cfg.budget, "k": cfg.k, "decisions": len(ev),
                     "same_decisions_for_every_system": True,
                     "cold_start": "viewers with no history get the popularity list from "
                                   "every system, so cold decisions are counted, not ranked"},
        "primary": paired[0],
        "leaderboard": leaderboard,
        "paired_bootstrap": paired,
        "slices_by_prior_positives": _slices(per),
        "slice_bootstrap": _slice_bootstrap(per, cfg, pairs_slice),
        "taste_shift": taste_shift_slices(per, ev, catalog, cfg, rankers),
        "win_loss_vs_popularity": _win_loss(per, dmeta, "popularity", champion),
        "miss_breakdown": {s: {k: leaderboard[s][k] for k in ("candidate_miss_rate",
                                                             "ranking_miss_rate")}
                           for s in ("popularity", "itemcf", "tower", champion)},
        "validation_reference_C": {"champion": m["champion_C"]},
        "seconds_total": round(time.perf_counter() - started, 2),
    }
    rdir = (reports_dir or REPORTS_DIR) / p.dataset_id
    write_json(rdir / "final_test_D.json", report)
    (rdir / "final_test_D.md").write_text(render_markdown(report))
    write_json(fdir / f"final_test_D_records_attempt{attempt['attempt']}.json", records)
    attempt["status"] = "completed"
    attempt["completed_utc"] = _now()
    _write_attempts(fdir, attempts)
    return report


def status(dataset: str, local_root: Path | None = None) -> dict:
    fdir = frozen_dir(dataset, local_root)
    mpath = fdir / "manifest.json"
    return {"frozen": mpath.is_file(),
            "champion": json.loads(mpath.read_text())["champion"] if mpath.is_file() else None,
            "attempts": _attempts(fdir)}


def render_markdown(r: dict) -> str:
    f = lambda x: "n/a" if x is None else f"{x:.4f}"  # noqa: E731
    a, pr, c = r["attempt"], r["primary"], r["counts"]
    L = [f"# Locked test: {r['dataset']}, window D", "", f"> **{r['label']}**", ""]
    if r["forced_rerun"]:
        L += [f"> **FORCED RERUN (attempt {a['attempt']}): {a['forced_rerun_reason']}**. "
              "Attempt 1 is the result of record.", ""]
    L += [f"- Opened {a['opened_utc']} (attempt {a['attempt']}); frozen "
          f"{r['frozen']['frozen_utc']}, manifest `{r['frozen']['manifest_sha256'][:16]}`",
          f"- Code `{r['frozen']['code_revision']}` · config `{r['frozen']['config_digest']}` "
          f"· seed {r['seeds']['numpy']}",
          f"- Champion (chosen on window C, before D): **{r['champion']}**",
          f"- Hardware: {r['hardware'].get('cpu')}, {r['hardware']['cpu_count']} cores", "",
          "## Primary comparison (declared before D was opened)", "",
          f"nDCG@10, {pr['other']} vs {pr['baseline']} on {pr['n']} viewers: "
          f"{pr['other_mean']:.4f} vs {pr['baseline_mean']:.4f}, difference "
          f"**{pr['abs_diff']:+.4f}** (95% CI [{pr['ci95'][0]:+.4f}, {pr['ci95'][1]:+.4f}]"
          + (f", relative {100 * pr['relative_lift']:+.1f}%" if pr["relative_lift"] is not None
             else "") + ").", "",
          "## Raw counts (window D)", ""]
    for k, v in c.items():
        L.append(f"- {k.replace('_', ' ')}: {v}")
    L += ["", f"## Every system (n = {r['protocol']['decisions']}, same decisions)", "",
          "| System | Recall@100 | nDCG@10 | HitRate@10 | Coverage@10 | Diversity@10 | "
          "Long-tail@10 | Candidate miss | Ranking miss |",
          "|---|---:|---:|---:|---:|---:|---:|---:|---:|"]
    for name, s in r["leaderboard"].items():
        star = " (champion)" if name == r["champion"] else ""
        L.append(f"| {name}{star} | {f(s['recall@100'])} | {f(s['ndcg@10'])} | "
                 f"{f(s['hit@10'])} | {f(s['coverage@10'])} | {f(s['diversity@10'])} | "
                 f"{f(s['long_tail_share@10'])} | {f(s['candidate_miss_rate'])} | "
                 f"{f(s['ranking_miss_rate'])} |")
    L += ["", "## Planned paired comparisons, nDCG@10 (viewers resampled, 95% CI)", "",
          "| Baseline → Other | Baseline | Other | Abs. diff | 95% CI | Relative |",
          "|---|---:|---:|---:|---|---:|"]
    for b in r["paired_bootstrap"]:
        rel = "n/a" if b["relative_lift"] is None else f"{100 * b['relative_lift']:+.1f}%"
        L.append(f"| {b['baseline']} → {b['other']} | {b['baseline_mean']:.4f} | "
                 f"{b['other_mean']:.4f} | {b['abs_diff']:+.4f} | "
                 f"[{b['ci95'][0]:+.4f}, {b['ci95'][1]:+.4f}] | {rel} |")
    L += ["", "## By viewers' prior likes", "",
          "| Slice | Baseline → Other | n | Abs. diff | 95% CI |", "|---|---|---:|---:|---|"]
    for b in r["slice_bootstrap"]:
        L.append(f"| {b['slice']} | {b['baseline']} → {b['other']} | {b['n']} | "
                 f"{b['abs_diff']:+.4f} | [{b['ci95'][0]:+.4f}, {b['ci95'][1]:+.4f}] |")
    t = r["taste_shift"]
    L += ["", "## Taste-shift slice (threshold from B, frozen)", "",
          "| Slice | n | popularity | tower_long_only | tower | ranker_no_recent | ranker |",
          "|---|---:|---:|---:|---:|---:|---:|"]
    for sl, e in t["slices"].items():
        v = e["ndcg@10"]
        L.append(f"| {sl} | {e['decisions']} | {v['popularity']:.4f} | "
                 f"{v['tower_long_only']:.4f} | {v['tower']:.4f} | "
                 f"{v['ranker_no_recent']:.4f} | {v['ranker']:.4f} |")
    L += ["", "## Failure analysis (aggregate only)", ""]
    for s, v in r["miss_breakdown"].items():
        L.append(f"- {s}: candidate miss {v['candidate_miss_rate']:.4f}, ranking miss "
                 f"{v['ranking_miss_rate']:.4f}")
    for k, v in r["win_loss_vs_popularity"].items():
        L.append(f"- {k}: {v}")
    L += ["", "No model, threshold or weight was changed after this window was opened.", ""]
    return "\n".join(L)
