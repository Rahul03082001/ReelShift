"""Train the two-tower model on window A, choose epochs on an internal A holdout, refit.

Protocol (all inside window A, before T0):
1. T_es = timestamp at 90% of A's events. Rows before T_es train; a fixed sample of rows in
   [T_es, T0) is the early-stopping holdout, scored by full-catalog Recall@100.
2. Train up to `max_epochs`, keep the best holdout epoch, stop after `patience` epochs
   without improvement.
3. Re-initialise with the same seed and refit on *all* A rows for the chosen number of
   epochs. That refit is the exported model.
Nothing from windows B, C or D is read.
"""

from __future__ import annotations

import platform
import resource
import time
from pathlib import Path

import numpy as np
import torch

from reelshift.baselines.registry import fit_catalog
from reelshift.config import Config, code_revision, runs_dir, write_json
from reelshift.data.catalog import Catalog
from reelshift.data.prepare import Prepared
from reelshift.retrieval.bundle import Bundle, export_bundle
from reelshift.retrieval.features import (
    TrainRows,
    build_rows,
    encode_contexts,
    negative_mask,
    target_log_q,
)
from reelshift.retrieval.model import TwoTower, in_batch_loss


def models_dir(dataset: str) -> Path:
    return runs_dir(dataset).parent / "models"


def peak_rss_mb() -> float:
    r = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
    return round(r / (1024 * 1024) if platform.system() == "Darwin" else r / 1024, 1)


def set_determinism(seed: int, threads: int) -> None:
    torch.manual_seed(seed)
    np.random.seed(seed)
    torch.set_num_threads(threads)
    torch.use_deterministic_algorithms(True)


def new_model(catalog: Catalog, tc: dict, use_recent: bool, seed: int) -> TwoTower:
    torch.manual_seed(seed)
    return TwoTower(catalog.genres, tc["id_dim"], tc["genre_dim"], tc["hidden"],
                    tc["out_dim"], use_recent)


def run_epoch(model, opt, tr: TrainRows, rows: np.ndarray, log_q: np.ndarray | None,
              rng: np.random.Generator, cfg: Config) -> dict:
    tc = cfg.tower
    model.train()
    order = rows[rng.permutation(rows.size)]
    picks = rng.random(order.size)  # one uniform draw per row picks its target
    losses, stats = [], {"masked_dup": 0, "masked_known": 0, "masked_unavailable": 0,
                         "rows_without_negatives": 0}
    lq = torch.from_numpy(log_q).float() if log_q is not None else None
    for start in range(0, order.size, tc["batch_size"]):
        b = order[start:start + tc["batch_size"]]
        if b.size < 2:
            continue
        sizes = tr.grp_off[b + 1] - tr.grp_off[b]
        targets = tr.grp_items[tr.grp_off[b] + (picks[start:start + b.size] * sizes)
                               .astype(np.int64)]
        mask, st = negative_mask(tr, b, targets, model.n_items)
        for k in stats:
            stats[k] += st[k]
        feats = encode_contexts([tr.context(i, cfg.max_history_positives) for i in b],
                                tr.genres, cfg.max_history_positives,
                                tc["recent_len"])
        t_idx = torch.from_numpy(targets + 2)
        loss = in_batch_loss(model.user_from(feats), model.item_vec(t_idx),
                             torch.from_numpy(mask), tc["temperature"],
                             lq[targets] if lq is not None else None)
        opt.zero_grad()
        loss.backward()
        for p in model.parameters():
            if p.grad is not None and not torch.isfinite(p.grad).all():
                raise FloatingPointError("non-finite gradient")
        opt.step()
        losses.append(float(loss.detach()))
    return {"loss": float(np.mean(losses)) if losses else float("nan"),
            "batches": len(losses), **stats}


def holdout_recall(model: TwoTower, tr: TrainRows, rows: np.ndarray, cfg: Config,
                   k: int = 100) -> tuple[float, int]:
    model.eval()
    with torch.no_grad():
        items = model.all_item_vecs().numpy()
    recalls = []
    for start in range(0, rows.size, 512):
        b = rows[start:start + 512]
        feats = encode_contexts([tr.context(i, cfg.max_history_positives) for i in b],
                                tr.genres, cfg.max_history_positives,
                                cfg.tower["recent_len"])
        with torch.no_grad():
            scores = model.user_from(feats).numpy() @ items.T
        for row, s in zip(b, scores, strict=True):
            seen = tr.prior_seen(row)
            targets = np.setdiff1d(tr.group(row), seen)
            if targets.size == 0:
                continue
            s = s.copy()
            s[seen] = -np.inf
            s[tr.first_ts > tr.row_ts[row]] = -np.inf  # not yet available at that time
            top = np.argpartition(-s, min(k, s.size - 1))[:k]
            recalls.append(np.isin(targets, top).mean())
    return (float(np.mean(recalls)) if recalls else 0.0), len(recalls)


def train_variant(p: Prepared, cfg: Config, name: str, use_recent: bool, logq: bool,
                  seed: int, tr: TrainRows | None = None, catalog: Catalog | None = None,
                  out_dir: Path | None = None) -> tuple[Bundle, dict]:
    tc = cfg.tower
    set_determinism(seed, int(tc["threads"]))
    started = time.perf_counter()
    catalog = catalog or fit_catalog(p, cfg)
    tr = tr or build_rows(p, catalog, cfg)
    a_ts = np.sort(p.ts[p.ts < p.cutoffs[0]])
    t_es = int(a_ts[int(np.floor(tc["early_stop_fraction"] * a_ts.size))])
    fit_rows = np.flatnonzero(tr.row_ts < t_es)
    hold_all = np.flatnonzero(tr.row_ts >= t_es)
    hold = np.sort(np.random.default_rng(seed).choice(
        hold_all, size=min(int(tc["holdout_rows"]), hold_all.size), replace=False))
    if fit_rows.size == 0 or hold.size == 0:
        raise RuntimeError("not enough window-A rows for training and early stopping")

    def optimizer(m):
        return torch.optim.AdamW(m.parameters(), lr=tc["lr"], weight_decay=tc["weight_decay"])

    # Phase 1: choose the epoch count on the internal holdout.
    model = new_model(catalog, tc, use_recent, seed)
    opt = optimizer(model)
    lq = target_log_q(tr, fit_rows, catalog.n_items) if logq else None
    rng = np.random.default_rng(seed)
    curve, best, best_epoch, bad = [], -1.0, 0, 0
    for epoch in range(1, int(tc["max_epochs"]) + 1):
        t = time.perf_counter()
        ep = run_epoch(model, opt, tr, fit_rows, lq, rng, cfg)
        rec, n_eval = holdout_recall(model, tr, hold, cfg)
        curve.append({"epoch": epoch, "train_loss": round(ep["loss"], 5),
                      "holdout_recall@100": round(rec, 5), "holdout_rows_scored": n_eval,
                      "seconds": round(time.perf_counter() - t, 2),
                      "rows_without_negatives": ep["rows_without_negatives"]})
        if rec > best + 1e-9:
            best, best_epoch, bad = rec, epoch, 0
        else:
            bad += 1
            if bad >= int(tc["patience"]):
                break
    # Phase 2: refit on all A rows for the chosen number of epochs.
    set_determinism(seed, int(tc["threads"]))
    all_rows = np.arange(tr.n_rows)
    model = new_model(catalog, tc, use_recent, seed)
    opt = optimizer(model)
    lq = target_log_q(tr, all_rows, catalog.n_items) if logq else None
    rng = np.random.default_rng(seed)
    refit = []
    for epoch in range(1, best_epoch + 1):
        ep = run_epoch(model, opt, tr, all_rows, lq, rng, cfg)
        refit.append({"epoch": epoch, "train_loss": round(ep["loss"], 5), **{
            k: v for k, v in ep.items() if k != "loss"}})
    runtime = round(time.perf_counter() - started, 1)
    summary = {
        "variant": name, "seed": seed, "use_recent": use_recent, "logq_correction": logq,
        "dataset": p.dataset_id, "fit_window": "A", "t_es": t_es,
        "rows": tr.stats, "fit_rows_phase1": int(fit_rows.size),
        "holdout_rows": int(hold.size), "curve_phase1": curve, "chosen_epochs": best_epoch,
        "best_holdout_recall@100": round(best, 5), "refit_all_A": refit,
        "parameters": model.n_params(), "runtime_seconds": runtime,
        "peak_rss_mb": peak_rss_mb(), "threads": int(tc["threads"]), "device": "cpu",
        "torch": torch.__version__,
    }
    meta = {
        "variant": name, "dataset": p.dataset_id, "seed": seed,
        "input_events_sha256": p.manifest["input_events_sha256"],
        "code_revision": code_revision(), "config_digest": cfg.digest(),
        "model": {"id_dim": tc["id_dim"], "genre_dim": tc["genre_dim"], "hidden": tc["hidden"],
                  "out_dim": tc["out_dim"], "use_recent": use_recent,
                  "hist_len": cfg.max_history_positives, "recent_len": tc["recent_len"],
                  "temperature": tc["temperature"], "logq_correction": logq,
                  "tied_input_embeddings": True},
        "training": {k: summary[k] for k in ("chosen_epochs", "best_holdout_recall@100",
                                              "parameters", "runtime_seconds", "t_es")},
    }
    out = out_dir or models_dir(p.dataset_id) / name
    bundle = export_bundle(model, catalog, meta, out)
    summary["bundle_id"] = bundle.meta["bundle_id"]
    summary["index_bytes"] = bundle.meta["index"]["bytes"]
    return bundle, summary


def variant_specs(cfg: Config) -> list[tuple[str, bool, bool, int]]:
    tc = cfg.tower
    specs = [(name, bool(v[0]), bool(v[1]), cfg.seed) for name, v in tc["variants"].items()]
    if "second_seed" in tc and "tower" in tc["variants"]:
        v = tc["variants"]["tower"]
        specs.append((f"tower_seed{tc['second_seed']}", bool(v[0]), bool(v[1]),
                      int(tc["second_seed"])))
    return specs


def train_all(p: Prepared, cfg: Config, reports_dir: Path, only: str | None = None) -> dict:
    catalog = fit_catalog(p, cfg)
    tr = build_rows(p, catalog, cfg)
    results = {}
    for name, use_recent, logq, seed in variant_specs(cfg):
        if only and name != only:
            continue
        _, summary = train_variant(p, cfg, name, use_recent, logq, seed, tr, catalog)
        results[name] = summary
        print(f"  [{name}] epochs={summary['chosen_epochs']} "
              f"holdout R@100={summary['best_holdout_recall@100']:.4f} "
              f"params={summary['parameters']} {summary['runtime_seconds']}s "
              f"bundle={summary['bundle_id']}", flush=True)
    report = {"label": ("FIXTURE - pipeline check only, NOT a research result"
                        if p.is_fixture else "MovieLens 1M - two-tower training on window A"),
              "dataset": p.dataset_id, "code_revision": code_revision(),
              "config_digest": cfg.digest(), "variants": results}
    write_json(reports_dir / p.dataset_id / "tower_training.json", report)
    return report
