"""Versioned serving releases with a known-good fallback and rollback.

A release is an immutable snapshot of what the server needs from training:
    local/<data>/releases/<release_id>/
        tower/   (copied two-tower bundle: weights, item matrix, ordered IDs, schema, checksums)
        ranker/  (copied ranker bundle: trees, feature schema, pool bundle ID, checksums)
        release.json (IDs, data hash, code revision, SHA-256 of every file above)
Pointers `CURRENT` and `PREVIOUS` name releases. `promote` verifies a release completely
before pointing at it. The server loads CURRENT; if it fails verification it serves PREVIOUS
and reports degraded readiness; if both fail it serves the popularity fallback only.
Baselines (popularity, genre, item-CF) are not copied: they are refit deterministically from
the hashed window-A data at startup, and the release records that hash.
"""

from __future__ import annotations

import hashlib
import json
import shutil
import time
from dataclasses import dataclass
from pathlib import Path

from reelshift.config import LOCAL_DIR, Config, code_revision, sha256_file
from reelshift.data.catalog import Catalog
from reelshift.data.prepare import Prepared
from reelshift.ranking.ranker import load_ranker
from reelshift.ranking.trees import TreeEnsemble
from reelshift.retrieval.bundle import Bundle, BundleError, load_bundle
from reelshift.retrieval.train import models_dir


def releases_dir(dataset: str) -> Path:
    return LOCAL_DIR / dataset / "releases"


@dataclass
class LoadedRelease:
    release_id: str
    meta: dict
    tower: Bundle
    ranker: TreeEnsemble
    ranker_meta: dict


def _files(root: Path) -> dict[str, str]:
    return {str(f.relative_to(root)): sha256_file(f) for f in sorted(root.rglob("*"))
            if f.is_file() and f.name != "release.json"}


def _write_pointer(root: Path, name: str, value: str) -> None:
    tmp = root / f".{name}.tmp"
    tmp.write_text(value + "\n")
    tmp.replace(root / name)


def read_pointer(root: Path, name: str) -> str | None:
    f = root / name
    return f.read_text().strip() or None if f.is_file() else None


def create_release(p: Prepared, cfg: Config, models_root: Path | None = None,
                   releases_root: Path | None = None) -> dict:
    sv = cfg.serving
    models = models_root or models_dir(p.dataset_id)
    root = releases_root or releases_dir(p.dataset_id)
    tower_src, ranker_src = models / sv["pool_variant"], models / sv["ranker_variant"]
    for d in (tower_src, ranker_src):
        if not (d / "bundle.json").is_file():
            raise BundleError(f"missing {d}; run `make train` and `make ranker` first")
    t_meta = json.loads((tower_src / "bundle.json").read_text())
    r_meta = json.loads((ranker_src / "bundle.json").read_text())
    if r_meta["pool_bundle_id"] != t_meta["bundle_id"]:
        raise BundleError("ranker was fit on a different tower bundle; refit the ranker")
    rid = "r-" + hashlib.sha256(
        f"{t_meta['bundle_id']}:{r_meta['bundle_id']}".encode()).hexdigest()[:10]
    out = root / rid
    if not out.exists():
        tmp = root / f".{rid}.tmp"
        if tmp.exists():
            shutil.rmtree(tmp)
        shutil.copytree(tower_src, tmp / "tower")
        shutil.copytree(ranker_src, tmp / "ranker")
        meta = {
            "release_id": rid, "dataset": p.dataset_id,
            "created_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
            "pipeline": f"{sv['pool_variant']} -> {sv['ranker_variant']}",
            "tower_variant": sv["pool_variant"], "ranker_variant": sv["ranker_variant"],
            "tower_bundle_id": t_meta["bundle_id"], "ranker_bundle_id": r_meta["bundle_id"],
            "ranker_feature_set": r_meta["training"]["feature_set"],
            "input_events_sha256": p.manifest["input_events_sha256"],
            "code_revision": code_revision(), "files": _files(tmp),
        }
        (tmp / "release.json").write_text(json.dumps(meta, indent=2) + "\n")
        tmp.rename(out)
    return json.loads((out / "release.json").read_text())


def verify_release(path: Path, catalog: Catalog, p: Prepared) -> LoadedRelease:
    """Load every component and check it against the release manifest and the data."""
    mf = path / "release.json"
    if not mf.is_file():
        raise BundleError(f"{path.name}: missing release.json")
    meta = json.loads(mf.read_text())
    if meta["dataset"] != p.dataset_id:
        raise BundleError(f"{path.name}: release is for {meta['dataset']}, not {p.dataset_id}")
    if meta["input_events_sha256"] != p.manifest["input_events_sha256"]:
        raise BundleError(f"{path.name}: release was built from different data")
    found = _files(path)
    if found != meta["files"]:
        bad = sorted(set(found.items()) ^ set(meta["files"].items()))
        raise BundleError(f"{path.name}: file checksums differ from release.json "
                          f"({', '.join(sorted({k for k, _ in bad}))})")
    tower = load_bundle(path / "tower", catalog)
    if tower.meta["bundle_id"] != meta["tower_bundle_id"]:
        raise BundleError(f"{path.name}: tower bundle ID mismatch")
    ens, rmeta = load_ranker(path / "ranker", tower.meta["bundle_id"])
    if rmeta["bundle_id"] != meta["ranker_bundle_id"]:
        raise BundleError(f"{path.name}: ranker bundle ID mismatch")
    return LoadedRelease(meta["release_id"], meta, tower, ens, rmeta)


def promote(root: Path, release_id: str, catalog: Catalog, p: Prepared) -> dict:
    verify_release(root / release_id, catalog, p)          # refuse a bad release up front
    current = read_pointer(root, "CURRENT")
    if current != release_id:
        if current:
            _write_pointer(root, "PREVIOUS", current)
        _write_pointer(root, "CURRENT", release_id)
    return {"current": release_id, "previous": read_pointer(root, "PREVIOUS")}


def rollback(root: Path, catalog: Catalog, p: Prepared) -> dict:
    prev, cur = read_pointer(root, "PREVIOUS"), read_pointer(root, "CURRENT")
    if not prev:
        raise BundleError("no previous release to roll back to")
    verify_release(root / prev, catalog, p)
    _write_pointer(root, "CURRENT", prev)
    if cur:
        _write_pointer(root, "PREVIOUS", cur)
    return {"current": prev, "previous": cur}


def load_serving(root: Path, catalog: Catalog, p: Prepared) -> tuple[LoadedRelease | None,
                                                                       dict]:
    """CURRENT if it verifies, else PREVIOUS (degraded), else None (popularity only)."""
    problems = []
    for pointer in ("CURRENT", "PREVIOUS"):
        rid = read_pointer(root, pointer)
        if not rid:
            problems.append(f"no {pointer} release")
            continue
        try:
            rel = verify_release(root / rid, catalog, p)
        except (BundleError, OSError, KeyError, ValueError) as e:
            problems.append(f"{pointer} {rid} rejected: {e}")
            continue
        status = "ready" if pointer == "CURRENT" else "degraded"
        return rel, {"status": status, "release": rid, "pointer": pointer,
                     "problems": problems}
    return None, {"status": "degraded", "release": None, "pointer": None,
                  "problems": problems + ["serving the popularity fallback only"]}
