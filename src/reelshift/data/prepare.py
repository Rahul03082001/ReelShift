"""`prepare`: ingest -> validate -> profile -> split manifest -> local snapshot."""

from __future__ import annotations

import json
import re
import time
from dataclasses import dataclass
from datetime import UTC, datetime
from pathlib import Path

import numpy as np

from reelshift.config import (
    FIXTURE_DIR,
    Config,
    prepared_dir,
    sha256_bytes,
    sha256_file,
    write_json,
)
from reelshift.data.movielens import DataError, Movie, read_dat_dir, read_ml1m_archive
from reelshift.data.split import (
    WINDOWS,
    assign_windows,
    build_manifest,
    cutoffs_from_manifest,
    iso,
)
from reelshift.data.validate import CleanData, validate

FIXTURE_DATA_DIR = FIXTURE_DIR / "demo"


@dataclass
class Prepared:
    dataset_id: str
    movies: dict[int, Movie]
    user: np.ndarray
    item: np.ndarray
    rating: np.ndarray
    ts: np.ndarray
    manifest: dict
    profile: dict
    ingestion: dict

    @property
    def cutoffs(self) -> list[int]:
        return cutoffs_from_manifest(self.manifest)

    @property
    def window(self) -> np.ndarray:
        return assign_windows(self.ts, self.cutoffs)

    def window_mask(self, name: str) -> np.ndarray:
        return self.window == WINDOWS.index(name)

    @property
    def is_fixture(self) -> bool:
        return self.dataset_id == "fixture"


def parse_md5_file(text: str) -> str:
    """Accept GNU (`<hex>  name`) and BSD (`MD5 (name) = <hex>`) checksum files."""
    found = re.findall(r"\b[0-9a-fA-F]{32}\b", text)
    if len(found) != 1:
        raise DataError("publisher .md5 file does not contain exactly one MD5 digest")
    return found[0].lower()


def _source_record(dataset: str, archive: Path | None) -> tuple[Path, dict]:
    if dataset == "fixture":
        files = {p.name: sha256_file(p) for p in sorted(FIXTURE_DATA_DIR.glob("*.dat"))}
        digest = sha256_bytes(json.dumps(files, sort_keys=True).encode())
        return FIXTURE_DATA_DIR, {"kind": "fixture-dir", "path": "fixtures/demo",
                                  "sha256": digest, "files": files,
                                  "publisher_checksum": "not applicable (original fixture)"}
    if dataset == "ml-1m":
        if archive is None:
            raise DataError("ml-1m needs --archive PATH to the official ml-1m.zip "
                            "(see `make download-ml1m`). Refusing to substitute fixture data.")
        archive = archive.expanduser().resolve()
        if not archive.is_file():
            raise DataError(f"MovieLens archive not found at {archive}. Download it with "
                            "`make download-ml1m` or pass ARCHIVE=/path/to/ml-1m.zip. "
                            "The ml-1m gate stays pending; fixture results are not a substitute.")
        digest = sha256_file(archive)
        record = {"kind": "zip", "path": str(archive), "bytes": archive.stat().st_size,
                  "sha256": digest}
        md5_file = archive.with_name(archive.name + ".md5")
        if md5_file.is_file():
            import hashlib

            expected = parse_md5_file(md5_file.read_text())
            actual = hashlib.md5(archive.read_bytes()).hexdigest()
            if expected != actual:
                raise DataError(f"publisher MD5 mismatch for {archive}: {actual} != {expected}")
            record["publisher_checksum"] = {"algorithm": "md5", "value": actual,
                                            "verified": True}
        else:
            record["publisher_checksum"] = "not found (place ml-1m.zip.md5 next to the archive)"
        return archive, record
    raise DataError(f"unknown dataset {dataset!r}; expected fixture or ml-1m")


def build_profile(clean: CleanData) -> dict:
    u, i, r, t = clean.user, clean.item, clean.rating, clean.ts
    users, per_user = np.unique(u, return_counts=True)
    items = np.unique(i)
    # (user, timestamp) groups with more than one event: bulk/tied rating sessions.
    key = np.stack([u, t], axis=1)
    _, group_sizes = np.unique(key, axis=0, return_counts=True)
    tied_groups = group_sizes[group_sizes > 1]
    pair = np.stack([u, i], axis=1)
    _, pair_counts = np.unique(pair, axis=0, return_counts=True)
    genre_counts: dict[str, int] = {}
    for m in clean.movies.values():
        for g in m.genres:
            genre_counts[g] = genre_counts.get(g, 0) + 1
    no_genre = sum(1 for m in clean.movies.values() if not m.genres)
    rated_without_any = len(set(clean.movies) - set(items.tolist()))
    q = np.percentile(per_user, [0, 25, 50, 75, 90, 99, 100])
    outlier_cut = q[5]
    return {
        "raw_rating_rows": clean.raw_rating_rows,
        "raw_movie_rows": clean.raw_movie_rows,
        "retained_events": clean.n_events,
        "retained_movies": len(clean.movies),
        "exact_duplicates_removed": clean.duplicates_removed,
        "rejected_by_reason": clean.rejection_counts(),
        "unique_users": int(users.size),
        "unique_rated_items": int(items.size),
        "movies_never_rated": rated_without_any,
        "date_range_utc": [iso(t.min()), iso(t.max())],
        "rating_distribution": {str(float(k)): int(v)
                                for k, v in zip(*np.unique(r, return_counts=True), strict=True)},
        "interactions_per_user": {
            "min": int(q[0]), "p25": float(q[1]), "median": float(q[2]), "p75": float(q[3]),
            "p90": float(q[4]), "p99": float(q[5]), "max": int(q[6]),
            "mean": round(float(per_user.mean()), 3),
        },
        "users_above_p99_interactions": int((per_user > outlier_cut).sum()),
        "repeated_user_item_pairs": int((pair_counts > 1).sum()),
        "timestamp_ties": {
            "user_timestamp_groups": int(group_sizes.size),
            "groups_with_ties": int(tied_groups.size),
            "events_in_tied_groups": int(tied_groups.sum()),
            "largest_tied_group": int(group_sizes.max()),
        },
        "genre_coverage": dict(sorted(genre_counts.items())),
        "movies_without_genre": no_genre,
        "sparsity": round(1.0 - clean.n_events / (users.size * max(items.size, 1)), 6),
        "notes": "Demographics, tags and genome scores are ignored. Year is display-only.",
    }


def prepare(dataset: str, cfg: Config, archive: Path | None = None,
            write: bool = True) -> Prepared:
    started = time.perf_counter()
    source_path, source = _source_record(dataset, archive)
    raw = read_dat_dir(source_path) if dataset == "fixture" else read_ml1m_archive(source_path)
    clean = validate(raw, cfg.allowed_ratings)
    profile = build_profile(clean)
    manifest = build_manifest(dataset, clean.user, clean.item, clean.rating, clean.ts,
                              cfg.split_fractions, source["sha256"])
    manifest["config_digest"] = cfg.digest()
    ingestion = {
        "dataset_id": dataset,
        "source": source,
        "parser": "reelshift.data.movielens (:: separated, latin-1, users.dat skipped)",
        "prepared_at_utc": datetime.now(tz=UTC).isoformat(timespec="seconds"),
        "seconds": round(time.perf_counter() - started, 3),
    }
    prepared = Prepared(dataset, clean.movies, clean.user, clean.item, clean.rating, clean.ts,
                        manifest, profile, ingestion)
    if write:
        save_prepared(prepared, clean)
    return prepared


def save_prepared(p: Prepared, clean: CleanData | None = None) -> Path:
    out = prepared_dir(p.dataset_id)
    out.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(out / "events.npz", user=p.user, item=p.item, rating=p.rating, ts=p.ts)
    (out / "movies.json").write_text(json.dumps(
        [{"item_id": m.item_id, "title": m.title, "genres": list(m.genres), "year": m.year}
         for m in p.movies.values()], ensure_ascii=False))
    write_json(out / "split_manifest.json", p.manifest)
    write_json(out / "data_profile.json", p.profile)
    write_json(out / "ingestion.json", p.ingestion)
    if clean is not None:
        with open(out / "rejected_rows.jsonl", "w") as f:
            for rej in clean.rejections:
                f.write(json.dumps(rej.as_dict()) + "\n")
    return out


def load_prepared(dataset: str) -> Prepared:
    d = prepared_dir(dataset)
    if not (d / "split_manifest.json").is_file():
        raise DataError(f"no prepared data for {dataset!r} in {d}. "
                        f"Run `make prepare DATA={dataset}` first.")
    ev = np.load(d / "events.npz")
    movies = {m["item_id"]: Movie(m["item_id"], m["title"], tuple(m["genres"]), m["year"])
              for m in json.loads((d / "movies.json").read_text())}
    manifest = json.loads((d / "split_manifest.json").read_text())
    from reelshift.data.split import events_hash

    if events_hash(ev["user"], ev["item"], ev["rating"], ev["ts"]) != \
            manifest["input_events_sha256"]:
        raise DataError(f"{d}: events do not match split_manifest.json hash; re-run prepare")
    return Prepared(dataset, movies, ev["user"], ev["item"], ev["rating"], ev["ts"], manifest,
                    json.loads((d / "data_profile.json").read_text()),
                    json.loads((d / "ingestion.json").read_text()))
