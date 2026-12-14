"""Isolated XGBoost fit: `python -m reelshift.ranking.xgb_fit <workdir>`.

Runs in its own process so XGBoost's OpenMP runtime never meets PyTorch's (see trees.py).
This module must not import torch or anything that does; a test checks that.

Input  (workdir): data.npz (X, y, group, fit_mask, es_mask, use_mask), job.json
Output (workdir): ranker.json (XGBoost model), result.json (curve, rounds, gain),
                  parity.npz (XGBoost's own margins on every usable row)
"""

from __future__ import annotations

import json
import sys
import time
from pathlib import Path

import numpy as np
import xgboost as xgb


def _matrix(X, y, group, keep, names):
    starts = np.r_[0, np.cumsum(group)[:-1]]
    rows = np.concatenate([np.arange(s, s + g) for s, g, k in
                           zip(starts, group, keep, strict=True) if k])
    d = xgb.DMatrix(X[rows], label=y[rows], feature_names=names)
    d.set_group(group[keep])
    return d, rows


def fit(workdir: Path) -> None:
    job = json.loads((workdir / "job.json").read_text())
    z = np.load(workdir / "data.npz")
    X, y, group = z["X"], z["y"], z["group"]
    names, params = job["features"], job["params"]
    started = time.perf_counter()
    d_fit, _ = _matrix(X, y, group, z["fit_mask"], names)
    d_es, _ = _matrix(X, y, group, z["es_mask"], names)
    curve: dict = {}
    b = xgb.train(params, d_fit, job["max_rounds"], evals=[(d_fit, "fit"), (d_es, "es")],
                  early_stopping_rounds=job["early_stopping_rounds"], evals_result=curve,
                  verbose_eval=False)
    rounds = int(b.best_iteration) + 1
    d_all, rows = _matrix(X, y, group, z["use_mask"], names)
    final = xgb.train(params, d_all, rounds)
    final.save_model(str(workdir / "ranker.json"))
    margins = final.predict(xgb.DMatrix(X[rows], feature_names=names), output_margin=True)
    np.savez(workdir / "parity.npz", rows=rows, margin=margins.astype(np.float64))
    gain = final.get_score(importance_type="gain")
    (workdir / "result.json").write_text(json.dumps({
        "chosen_rounds": rounds,
        "best_es_ndcg@10": round(float(b.best_score), 5),
        "es_curve_ndcg@10": [round(float(x), 5) for x in curve["es"]["ndcg@10"]],
        "feature_gain": {k: round(v, 4) for k, v in sorted(gain.items(), key=lambda x: -x[1])},
        "xgboost": xgb.__version__,
        "seconds": round(time.perf_counter() - started, 2),
        "torch_loaded_in_fit_process": "torch" in sys.modules,
    }, indent=2))


if __name__ == "__main__":
    fit(Path(sys.argv[1]))
