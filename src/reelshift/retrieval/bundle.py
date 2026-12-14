"""Versioned model bundle: weights + exported item matrix + ordered IDs + config + checksums.

`load_bundle` refuses a bundle whose files fail their checksums, whose item IDs or catalog
digest differ from the catalog it is served against, or whose feature schema is different.
Exports are written to a temporary folder and swapped in only after every file is complete,
so a failed export leaves the previous bundle in place.
"""

from __future__ import annotations

import json
import shutil
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import torch

from reelshift.baselines.base import RankedList, Recommender, rank_eligible
from reelshift.config import sha256_bytes, sha256_file
from reelshift.data.catalog import Catalog, UserContext
from reelshift.retrieval.features import FEATURE_SCHEMA, encode_contexts
from reelshift.retrieval.model import TwoTower

FILES = ("model.pt", "item_matrix.npy", "item_ids.npy")


class BundleError(RuntimeError):
    pass


def catalog_digest(catalog: Catalog) -> str:
    h = (catalog.item_ids.astype("<i8").tobytes() + "|".join(catalog.genre_vocab).encode()
         + catalog.genres.astype("<f8").tobytes())
    return sha256_bytes(h)[:16]


@dataclass
class Bundle:
    model: TwoTower
    item_matrix: np.ndarray   # (n_items, d) float32, L2-normalised, catalog order
    item_ids: np.ndarray
    meta: dict
    path: Path


def export_bundle(model: TwoTower, catalog: Catalog, meta: dict, out_dir: Path) -> Bundle:
    model.eval()
    with torch.no_grad():
        items = np.ascontiguousarray(model.all_item_vecs().numpy().astype(np.float32))
    tmp = out_dir.with_name(out_dir.name + ".tmp")
    if tmp.exists():
        shutil.rmtree(tmp)
    tmp.mkdir(parents=True)
    torch.save(model.state_dict(), tmp / "model.pt")
    np.save(tmp / "item_matrix.npy", items)
    np.save(tmp / "item_ids.npy", catalog.item_ids.astype(np.int64))
    meta = dict(meta)
    meta.update({
        "feature_schema": FEATURE_SCHEMA,
        "catalog_digest": catalog_digest(catalog),
        "n_items": catalog.n_items,
        "index": {"kind": "exact (dense dot product over all catalog items)",
                  "dtype": "float32", "shape": list(items.shape),
                  "bytes": int(items.nbytes)},
        "files": {f: sha256_file(tmp / f) for f in FILES},
    })
    meta["bundle_id"] = sha256_bytes(json.dumps(meta["files"], sort_keys=True).encode())[:12]
    (tmp / "bundle.json").write_text(json.dumps(meta, indent=2) + "\n")
    prev = out_dir.with_name(out_dir.name + ".prev")
    if prev.exists():
        shutil.rmtree(prev)
    if out_dir.exists():
        out_dir.rename(prev)
    tmp.rename(out_dir)
    if prev.exists():
        shutil.rmtree(prev)
    return Bundle(model, items, catalog.item_ids.copy(), meta, out_dir)


def load_bundle(path: Path, catalog: Catalog) -> Bundle:
    meta_path = path / "bundle.json"
    if not meta_path.is_file():
        raise BundleError(f"no bundle at {path}; run `make train` first")
    meta = json.loads(meta_path.read_text())
    for f in FILES:
        if not (path / f).is_file():
            raise BundleError(f"{path}: missing {f}")
        if sha256_file(path / f) != meta["files"][f]:
            raise BundleError(f"{path}: checksum mismatch for {f}")
    if meta["feature_schema"] != FEATURE_SCHEMA:
        raise BundleError(f"{path}: feature schema {meta['feature_schema']!r} != code's")
    item_ids = np.load(path / "item_ids.npy")
    if not np.array_equal(item_ids, catalog.item_ids) or \
            meta["catalog_digest"] != catalog_digest(catalog):
        raise BundleError(f"{path}: bundle was built for a different catalog")
    m = meta["model"]
    model = TwoTower(catalog.genres, m["id_dim"], m["genre_dim"], m["hidden"], m["out_dim"],
                     m["use_recent"])
    model.load_state_dict(torch.load(path / "model.pt", weights_only=True))
    model.eval()
    items = np.load(path / "item_matrix.npy")
    return Bundle(model, items, item_ids, meta, path)


class TowerRetriever(Recommender):
    """Exact retrieval: user vector · every item vector, seen items masked before top-k."""

    def __init__(self, catalog: Catalog, bundle: Bundle, name: str = "tower"):
        super().__init__(catalog)
        self.bundle, self.name = bundle, name
        self.hist_len = bundle.meta["model"]["hist_len"]
        self.recent_len = bundle.meta["model"]["recent_len"]

    def user_vector(self, ctx: UserContext) -> np.ndarray:
        feats = encode_contexts([ctx], self.catalog.genres, self.hist_len, self.recent_len)
        with torch.no_grad():
            return self.bundle.model.user_from(feats)[0].numpy()

    def score(self, liked: np.ndarray, ctx: UserContext | None = None) -> np.ndarray:
        if liked.size == 0:  # no history: no personalised signal; caller falls back
            return np.zeros(self.catalog.n_items)
        if ctx is None:
            ctx = UserContext(liked, np.zeros(0, dtype=np.int64), np.zeros(0, dtype=np.int64),
                              int(liked.size), int(liked.size))
        u = self.user_vector(ctx)
        return (self.bundle.item_matrix @ u).astype(np.float64)

    def recommend(self, liked, exclude, budget, ctx=None) -> RankedList:
        s = self.score(liked, ctx)
        top = rank_eligible(s, exclude, self.catalog.tiebreak, budget)
        supported = np.full(top.size, liked.size > 0)  # every ranked item is a model score
        return RankedList(self.name, top, s[top], supported, fallback=liked.size == 0)

    def explain(self, liked: np.ndarray, j: int) -> str:
        if liked.size == 0:
            return "No history yet (popularity order)"
        sims = self.bundle.item_matrix[liked] @ self.bundle.item_matrix[j]
        nearest = int(liked[int(np.argmax(sims))])
        return f"Close in the learned space to {self.catalog.title(nearest)}"
