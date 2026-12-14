"""NumPy scorer for a saved XGBoost tree ensemble (JSON model format), with no xgboost import.

Why: on macOS the PyTorch and XGBoost wheels each load their own OpenMP runtime, and two
runtimes in one process abort (OMP Error #15). The feed path needs the tower (PyTorch), so it
scores the ranker with this evaluator instead. XGBoost itself only runs in an isolated
training process (xgb_fit.py), which also checks that this evaluator reproduces its
predictions on every training row before a bundle is written.

Semantics follow XGBoost's numeric splits: features are compared as float32, a row goes left
when `x < threshold`, missing values (NaN) follow `default_left`, and the margin is
base_score + the sum of leaf values. Only numeric splits from a gbtree booster are supported;
anything else is rejected rather than scored wrongly.
"""

from __future__ import annotations

import json
import re
from pathlib import Path

import numpy as np


class TreeFormatError(ValueError):
    pass


class TreeEnsemble:
    def __init__(self, model: dict):
        learner = model["learner"]
        gb = learner["gradient_booster"]
        if gb.get("name") != "gbtree":
            raise TreeFormatError(f"unsupported booster {gb.get('name')!r}")
        trees = gb["model"]["trees"]
        self.feature_names = list(learner.get("feature_names", []))
        base = re.findall(r"[-+0-9.eE]+", learner["learner_model_param"]["base_score"])
        if len(base) != 1:
            raise TreeFormatError("expected one base_score")
        self.base_score = float(base[0])
        self.n_trees = len(trees)
        width = max((len(t["left_children"]) for t in trees), default=1)
        shape = (max(self.n_trees, 1), width)
        self.left = np.full(shape, -1, dtype=np.int64)
        self.right = np.full(shape, -1, dtype=np.int64)
        self.feat = np.zeros(shape, dtype=np.int64)
        self.cond = np.zeros(shape, dtype=np.float32)
        self.dleft = np.zeros(shape, dtype=bool)
        for t, tree in enumerate(trees):
            if any(int(x) != 0 for x in tree.get("split_type", [])) or tree.get("categories"):
                raise TreeFormatError("categorical splits are not supported")
            n = len(tree["left_children"])
            self.left[t, :n] = tree["left_children"]
            self.right[t, :n] = tree["right_children"]
            self.feat[t, :n] = tree["split_indices"]
            self.cond[t, :n] = np.asarray(tree["split_conditions"], dtype=np.float32)
            self.dleft[t, :n] = np.asarray(tree["default_left"], dtype=bool)
        if self.n_trees == 0:
            self.cond[:] = 0.0
        # Longest root-to-leaf path bounds the number of steps.
        self.depth = self._max_depth()

    def _max_depth(self) -> int:
        depth = 0
        for t in range(self.n_trees):
            stack = [(0, 0)]
            while stack:
                node, d = stack.pop()
                if self.left[t, node] == -1:
                    depth = max(depth, d)
                else:
                    stack += [(self.left[t, node], d + 1), (self.right[t, node], d + 1)]
        return depth

    @classmethod
    def load(cls, path: Path) -> TreeEnsemble:
        return cls(json.loads(Path(path).read_text()))

    def predict(self, X: np.ndarray) -> np.ndarray:
        """Margin per row (float64 sum of float32 leaf values)."""
        X = np.asarray(X, dtype=np.float32)
        if X.ndim != 2 or (self.feature_names and X.shape[1] != len(self.feature_names)):
            raise TreeFormatError(f"expected {len(self.feature_names)} features, got {X.shape}")
        rows = X.shape[0]
        if self.n_trees == 0 or rows == 0:
            return np.full(rows, self.base_score)
        t_idx = np.arange(self.n_trees)[:, None]
        node = np.zeros((self.n_trees, rows), dtype=np.int64)
        r_idx = np.broadcast_to(np.arange(rows), node.shape)
        for _ in range(self.depth):
            left = self.left[t_idx, node]
            leaf = left == -1
            x = X[r_idx, self.feat[t_idx, node]]
            go_left = np.where(np.isnan(x), self.dleft[t_idx, node], x < self.cond[t_idx, node])
            node = np.where(leaf, node, np.where(go_left, left, self.right[t_idx, node]))
        leaf_vals = self.cond[t_idx, node].astype(np.float64)
        return self.base_score + leaf_vals.sum(axis=0)
