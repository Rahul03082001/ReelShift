"""XGBoost learning-to-rank over a fixed candidate pool, fit on window B only.

1. For every evaluable window-B decision (one per viewer), take the base tower's top 100
   unseen candidates and compute features with the frozen window-A models (features.py).
   A candidate's label is 1 if it is one of the decision's targets (a future positive
   rating), else 0. Unrated candidates are unjudged proxy negatives, not known dislikes.
2. Groups whose labels are all identical (usually: no target in the pool) are counted and
   left out of fitting, because a pairwise objective cannot learn from them. They are never
   dropped from evaluation.
3. Sort B decisions by time. Fit on the first 80%, choose the number of boosting rounds by
   nDCG@10 on the last 20% (groups kept whole), then refit on all usable B groups.

Reranking only reorders the pool, so Recall@100 cannot change; the validation runner
asserts this for every decision.

XGBoost runs only in a child process (xgb_fit.py) and the bundle is scored with a NumPy tree
evaluator (trees.py): PyTorch and XGBoost cannot share a process on macOS (two OpenMP
runtimes). Each fit checks that the evaluator reproduces XGBoost's margins on every row.
"""

from __future__ import annotations

import json
import shutil
import subprocess
import sys
import tempfile
import time
from dataclasses import dataclass
from pathlib import Path

import numpy as np

from reelshift.baselines.base import RankedList, Recommender
from reelshift.baselines.registry import fit_baselines, fit_catalog
from reelshift.config import Config, code_revision, sha256_file, write_json
from reelshift.data.catalog import Catalog, History, UserContext, user_context
from reelshift.data.prepare import Prepared
from reelshift.evaluation.examples import Decision, build_decisions
from reelshift.ranking.features import FEATURE_SETS, SCHEMA, Sources, pool_features, select
from reelshift.ranking.trees import TreeEnsemble
from reelshift.retrieval.bundle import BundleError, TowerRetriever, load_bundle
from reelshift.retrieval.train import models_dir


class RankerError(RuntimeError):
    pass


# --------------------------------------------------------------------------- taste shift
def taste_shift_tvd(history: History, catalog: Catalog, min_positives: int,
                    recent: int) -> float | None:
    """Total variation distance between genre mixes of the last `recent` positives and older
    positives, from history alone. None if too few positives or no genre mass.

    "Last" follows History order (timestamp desc, then item ID asc), so a tie at the boundary
    is split deterministically by item ID: documented, not hidden.
    """
    pos = [catalog.idx(x) for x in history.positives]
    pos = [x for x in pos if x is not None]
    if len(pos) < min_positives:
        return None
    G = catalog.genres
    r, o = G[pos[:recent]].sum(axis=0), G[pos[recent:]].sum(axis=0)
    if r.sum() == 0 or o.sum() == 0:
        return None
    return float(0.5 * np.abs(r / r.sum() - o / o.sum()).sum())


# --------------------------------------------------------------------------- datasets
@dataclass
class RankData:
    X: np.ndarray            # (rows, FEATURES)
    y: np.ndarray
    group: np.ndarray        # rows per decision, in decision order
    dec_ts: np.ndarray
    n_targets: np.ndarray    # eligible targets per decision (incl. those outside the pool)


def build_sources(p: Prepared, cfg: Config, pool_variant: str,
                  models_root: Path | None = None) -> tuple[Catalog, Sources, dict]:
    catalog = fit_catalog(p, cfg)
    models, _ = fit_baselines(p, catalog, cfg)
    root = models_root or models_dir(p.dataset_id)
    bundle = load_bundle(root / pool_variant, catalog)
    if bundle.meta["input_events_sha256"] != p.manifest["input_events_sha256"]:
        raise BundleError(f"{pool_variant}: tower bundle was trained on different data")
    src = Sources(catalog, TowerRetriever(catalog, bundle, pool_variant), models["itemcf"],
                  models["content"], models["popularity"], int(cfg.tower["recent_len"]))
    return catalog, src, models


def build_rank_data(decisions: list[Decision], src: Sources, cfg: Config) -> RankData:
    Xs, ys, groups, ts, nt = [], [], [], [], []
    for d in decisions:
        ctx = user_context(src.catalog, d.history, cfg.max_history_positives)
        pool, X = pool_features(src, ctx, cfg.budget)
        Xs.append(X)
        ys.append(np.isin(pool, np.fromiter(d.targets, dtype=np.int64)).astype(np.float32))
        groups.append(pool.size)
        ts.append(d.decision_ts)
        nt.append(len(d.targets))
    return RankData(np.vstack(Xs), np.concatenate(ys), np.asarray(groups), np.asarray(ts),
                    np.asarray(nt))


PARITY_ATOL = 1e-5


def fit_ranker(data: RankData, feature_set: str, cfg: Config,
               workroot: Path) -> tuple[Path, dict]:
    """Fit in an isolated process. Returns (work dir holding ranker.json, summary)."""
    rc = cfg.ranker
    starts = np.r_[0, np.cumsum(data.group)[:-1]]
    pos_per_group = np.array([data.y[s:s + g].sum() for s, g in
                              zip(starts, data.group, strict=True)])
    identical = (pos_per_group == 0) | (pos_per_group == data.group)
    order = np.argsort(data.dec_ts, kind="stable")
    cut = data.dec_ts[order[int(np.floor(rc["es_fraction"] * order.size))]] \
        if order.size else 0
    early = data.dec_ts < cut
    fit_mask, es_mask = early & ~identical, ~early & ~identical
    if fit_mask.sum() < 10 or es_mask.sum() < 5:
        raise RankerError(f"too few usable B groups (fit {fit_mask.sum()}, "
                          f"early-stop {es_mask.sum()}); keep fusion order instead")
    params = {"objective": "rank:ndcg", "eval_metric": "ndcg@10", "eta": rc["eta"],
              "max_depth": rc["max_depth"], "min_child_weight": rc["min_child_weight"],
              "subsample": rc["subsample"], "colsample_bytree": rc["colsample_bytree"],
              "lambda": rc["lambda"], "tree_method": "hist", "seed": cfg.seed,
              "nthread": rc["threads"]}
    names = list(FEATURE_SETS[feature_set])
    work = Path(tempfile.mkdtemp(prefix=f"fit-{feature_set}-", dir=workroot))
    try:
        Xs = select(data.X, feature_set).astype(np.float32)
        np.savez(work / "data.npz", X=Xs, y=data.y, group=data.group, fit_mask=fit_mask,
                 es_mask=es_mask, use_mask=~identical)
        (work / "job.json").write_text(json.dumps({
            "features": names, "params": params, "max_rounds": rc["max_rounds"],
            "early_stopping_rounds": rc["early_stopping_rounds"]}))
        proc = subprocess.run([sys.executable, "-m", "reelshift.ranking.xgb_fit", str(work)],
                              capture_output=True, text=True)
        if proc.returncode != 0:
            raise RankerError(f"isolated XGBoost fit failed:\n{proc.stderr[-2000:]}")
        res = json.loads((work / "result.json").read_text())
        if res["torch_loaded_in_fit_process"]:
            raise RankerError("the XGBoost fit process imported torch; isolation is broken")
        # Parity: the NumPy evaluator must reproduce XGBoost's margins on every usable row.
        ens = TreeEnsemble.load(work / "ranker.json")
        if ens.feature_names != names:
            raise RankerError("saved ranker feature names differ from the feature set")
        par = np.load(work / "parity.npz")
        diff = float(np.max(np.abs(ens.predict(Xs[par["rows"]]) - par["margin"]))) \
            if par["rows"].size else 0.0
        if diff > PARITY_ATOL:
            raise RankerError(f"NumPy tree evaluator differs from XGBoost by {diff:.2e}")
    except BaseException:
        shutil.rmtree(work, ignore_errors=True)
        raise
    summary = {
        "feature_set": feature_set, "features": names,
        "b_decisions": int(data.group.size), "rows": int(data.y.size),
        "positive_rows": int(data.y.sum()),
        "groups_all_identical_labels": int(identical.sum()),
        "groups_without_target_in_pool": int((pos_per_group == 0).sum()),
        "fit_groups": int(fit_mask.sum()), "early_stop_groups": int(es_mask.sum()),
        "early_stop_cut_ts": int(cut), "refit_groups": int((~identical).sum()),
        **{k: res[k] for k in ("chosen_rounds", "best_es_ndcg@10", "es_curve_ndcg@10",
                               "feature_gain", "xgboost", "seconds")},
        "params": params, "n_trees": ens.n_trees,
        "parity_rows": int(par["rows"].size), "parity_max_abs_diff": diff,
    }
    return work, summary


def export_ranker(work: Path, meta: dict, out: Path) -> dict:
    tmp = out.with_name(out.name + ".tmp")
    if tmp.exists():
        shutil.rmtree(tmp)
    tmp.mkdir(parents=True)
    shutil.copyfile(work / "ranker.json", tmp / "ranker.json")
    meta = dict(meta, schema=SCHEMA, files={"ranker.json": sha256_file(tmp / "ranker.json")})
    meta["bundle_id"] = meta["files"]["ranker.json"][:12]
    (tmp / "bundle.json").write_text(json.dumps(meta, indent=2) + "\n")
    if out.exists():
        shutil.rmtree(out)
    tmp.rename(out)
    return meta


def load_ranker(path: Path, pool_bundle_id: str) -> tuple[TreeEnsemble, dict]:
    meta_path = path / "bundle.json"
    if not meta_path.is_file():
        raise BundleError(f"no ranker at {path}; run `make ranker` first")
    meta = json.loads(meta_path.read_text())
    if sha256_file(path / "ranker.json") != meta["files"]["ranker.json"]:
        raise BundleError(f"{path}: checksum mismatch for ranker.json")
    if meta["schema"] != SCHEMA:
        raise BundleError(f"{path}: feature schema differs from the code's")
    if meta["pool_bundle_id"] != pool_bundle_id:
        raise BundleError(f"{path}: ranker was fit on tower bundle {meta['pool_bundle_id']}, "
                          f"but {pool_bundle_id} is loaded; refit the ranker")
    ens = TreeEnsemble.load(path / "ranker.json")
    if ens.feature_names != meta["training"]["features"]:
        raise BundleError(f"{path}: model feature names differ from its metadata")
    return ens, meta


def train_rankers(p: Prepared, cfg: Config, reports_dir: Path,
                  models_root: Path | None = None) -> dict:
    root = models_root or models_dir(p.dataset_id)
    results, threshold_info = {}, None
    by_pool: dict[str, list[tuple[str, str]]] = {}
    for name, (pool, fset) in cfg.ranker["variants"].items():
        by_pool.setdefault(pool, []).append((name, fset))
    for pool, variants in by_pool.items():
        catalog, src, _ = build_sources(p, cfg, pool, root)
        ds = build_decisions(p, catalog, cfg, "B")
        dec = ds.evaluable
        t = time.perf_counter()
        data = build_rank_data(dec, src, cfg)
        feat_s = round(time.perf_counter() - t, 2)
        if threshold_info is None:
            ts = cfg.taste_shift
            tvd = [taste_shift_tvd(d.history, catalog, ts["min_positives"], ts["recent"])
                   for d in dec]
            vals = np.array([v for v in tvd if v is not None])
            threshold_info = {
                "window": "B", "decisions": len(dec), "defined": int(vals.size),
                "quantile": ts["quantile"],
                "threshold": round(float(np.quantile(vals, ts["quantile"])), 6)
                if vals.size else None,
                "rule": f">= {ts['min_positives']} positives; TVD of genre mix, last "
                        f"{ts['recent']} vs older positives; threshold = B quantile, frozen",
            }
        for name, fset in variants:
            root.mkdir(parents=True, exist_ok=True)
            work, summary = fit_ranker(data, fset, cfg, root)
            summary["feature_seconds"] = feat_s
            meta = {"variant": name, "dataset": p.dataset_id, "fit_window": "B",
                    "pool_variant": pool, "pool_bundle_id": src.tower.bundle.meta["bundle_id"],
                    "input_events_sha256": p.manifest["input_events_sha256"],
                    "code_revision": code_revision(), "config_digest": cfg.digest(),
                    "taste_shift": threshold_info, "training": summary}
            meta = export_ranker(work, meta, root / name)
            shutil.rmtree(work)
            summary["bundle_id"] = meta["bundle_id"]
            results[name] = summary
            print(f"  [{name}] pool={pool} features={fset} rounds={summary['chosen_rounds']} "
                  f"B es nDCG@10={summary['best_es_ndcg@10']:.4f} "
                  f"usable groups={summary['refit_groups']}/{summary['b_decisions']} "
                  f"bundle={meta['bundle_id']}", flush=True)
    report = {"label": ("FIXTURE - pipeline check only, NOT a research result"
                        if p.is_fixture else "MovieLens 1M - ranker fit on window B"),
              "dataset": p.dataset_id, "code_revision": code_revision(),
              "taste_shift": threshold_info, "variants": results}
    write_json(reports_dir / p.dataset_id / "ranker_training.json", report)
    return report


# --------------------------------------------------------------------------- serving
class PoolReranker(Recommender):
    """Reorders the base tower's candidate pool with a scoring rule. Never adds items."""

    def __init__(self, src: Sources, name: str, scorer, budget: int):
        super().__init__(src.catalog)
        self.src, self.name, self.scorer, self.budget = src, name, scorer, budget

    def rank(self, ctx: UserContext, budget: int, tower_list=None, timings: dict | None = None):
        """(order into pool, scores, pool, features). Shared by validation and the server."""
        t0 = time.perf_counter()
        pool, X = pool_features(self.src, ctx, budget, tower_list)
        t1 = time.perf_counter()
        s = np.asarray(self.scorer(X), dtype=np.float64)
        order = np.lexsort((self.catalog.tiebreak[pool], -s))
        if timings is not None:
            timings["features"] = 1000 * (t1 - t0)
            timings["ranking"] = 1000 * (time.perf_counter() - t1)
        return order, s, pool, X

    def recommend(self, liked, exclude, budget, ctx: UserContext | None = None) -> RankedList:
        if liked.size == 0 or ctx is None:
            raise ValueError("pool rerankers need a non-empty history and its context")
        order, s, pool, _ = self.rank(ctx, budget)
        return RankedList(self.name, pool[order], s[order], np.ones(pool.size, dtype=bool))

    def explain(self, liked, j) -> str:
        return "Reranked from two-tower candidates"


def ensemble_scorer(ens: TreeEnsemble, feature_set: str):
    def score(X: np.ndarray) -> np.ndarray:
        return ens.predict(select(X, feature_set))
    return score

