"""Configuration, paths and reproducibility helpers."""

from __future__ import annotations

import hashlib
import json
import os
import random
import tomllib
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import numpy as np

REPO_ROOT = Path(__file__).resolve().parents[2]
CONFIG_DIR = REPO_ROOT / "configs"
FIXTURE_DIR = REPO_ROOT / "fixtures"
REPORTS_DIR = REPO_ROOT / "reports"
LOCAL_DIR = Path(os.environ.get("REELSHIFT_LOCAL_DIR", REPO_ROOT / "local"))

DATASETS = ("fixture", "ml-1m")


@dataclass(frozen=True)
class Config:
    seed: int
    split_fractions: tuple[float, ...]
    positive_threshold: int
    low_rating_max: int
    min_prior_items: int
    min_prior_positives: int
    horizon_groups: int
    budget: int
    k: int
    max_history_positives: int
    cf_neighbors: int
    cf_shrinkage: float
    cf_block_size: int
    rrf_k: int
    hybrid_weights: dict[str, float]
    bootstrap_resamples: int
    long_tail_head_fraction: float
    allowed_ratings: tuple[float, ...]
    tower: dict[str, Any] = field(default_factory=dict)
    ranker: dict[str, Any] = field(default_factory=dict)
    taste_shift: dict[str, Any] = field(default_factory=dict)
    serving: dict[str, Any] = field(default_factory=dict)
    raw: dict[str, Any] = field(repr=False, default_factory=dict)

    def digest(self) -> str:
        """Stable hash of the configuration, stored in manifests and reports."""
        return sha256_bytes(json.dumps(self.raw, sort_keys=True).encode())[:16]


def load_config(path: Path | None = None) -> Config:
    path = path or CONFIG_DIR / "default.toml"
    raw = tomllib.loads(path.read_text())
    return Config(
        seed=int(raw["seed"]),
        split_fractions=tuple(float(f) for f in raw["split"]["fractions"]),
        positive_threshold=int(raw["labels"]["positive_threshold"]),
        low_rating_max=int(raw["labels"]["low_rating_max"]),
        min_prior_items=int(raw["labels"]["min_prior_items"]),
        min_prior_positives=int(raw["labels"]["min_prior_positives"]),
        horizon_groups=int(raw["labels"]["horizon_groups"]),
        budget=int(raw["candidates"]["budget"]),
        k=int(raw["candidates"]["k"]),
        max_history_positives=int(raw["candidates"]["max_history_positives"]),
        cf_neighbors=int(raw["itemcf"]["neighbors"]),
        cf_shrinkage=float(raw["itemcf"]["shrinkage"]),
        cf_block_size=int(raw["itemcf"]["block_size"]),
        rrf_k=int(raw["hybrid"]["rrf_k"]),
        hybrid_weights={k: float(v) for k, v in raw["hybrid"]["weights"].items()},
        bootstrap_resamples=int(raw["evaluation"]["bootstrap_resamples"]),
        long_tail_head_fraction=float(raw["evaluation"]["long_tail_head_fraction"]),
        allowed_ratings=tuple(float(r) for r in raw["data"]["ml-1m"]["allowed_ratings"]),
        tower=dict(raw.get("tower", {})),
        ranker=dict(raw.get("ranker", {})),
        taste_shift=dict(raw.get("taste_shift", {})),
        serving=dict(raw.get("serving", {})),
        raw=raw,
    )


def seed_everything(seed: int) -> dict[str, int]:
    """Seed every RNG we use and return what was seeded (stored in reports)."""
    random.seed(seed)
    np.random.seed(seed)
    seeded = {"python": seed, "numpy": seed}
    try:  # torch arrives in Milestone 2; seed it when present.
        import torch  # type: ignore

        torch.manual_seed(seed)
        seeded["torch"] = seed
    except ImportError:
        pass
    return seeded


def sha256_bytes(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def sha256_file(path: Path, chunk: int = 1 << 20) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        while block := f.read(chunk):
            h.update(block)
    return h.hexdigest()


def code_revision() -> str:
    """Content hash of the source tree. Works with or without git."""
    h = hashlib.sha256()
    src = REPO_ROOT / "src" / "reelshift"
    for p in sorted(src.rglob("*.py")):
        h.update(str(p.relative_to(src)).encode())
        h.update(p.read_bytes())
    h.update((CONFIG_DIR / "default.toml").read_bytes())
    return "src-" + h.hexdigest()[:16]


def write_json(path: Path, obj: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(obj, indent=2, sort_keys=False, default=_json_default) + "\n")


def _json_default(o: Any) -> Any:
    if isinstance(o, np.integer):
        return int(o)
    if isinstance(o, np.floating):
        return float(o)
    if isinstance(o, np.ndarray):
        return o.tolist()
    raise TypeError(f"not JSON serialisable: {type(o)}")


def prepared_dir(dataset: str) -> Path:
    return LOCAL_DIR / dataset / "prepared"


def runs_dir(dataset: str) -> Path:
    return LOCAL_DIR / dataset / "runs"
