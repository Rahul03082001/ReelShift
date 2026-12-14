"""Global chronological split with a frozen, hashable manifest.

Windows: A = ts < T0 (base training), B = [T0, T1) (ranker fit),
         C = [T1, T2) (validation), D = ts >= T2 (locked test).

Each cutoff is the timestamp found at the configured cumulative event fraction. Every
event sharing a timestamp lands in the same window, so no timestamp group straddles
a boundary. The manifest is computed once and then *applied*, never recomputed, so a
later event can never move an earlier cutoff.
"""

from __future__ import annotations

from datetime import UTC, datetime

import numpy as np

from reelshift.config import sha256_bytes
from reelshift.data.movielens import DataError

WINDOWS = ("A", "B", "C", "D")
LOCKED_WINDOW = "D"


def iso(ts: int) -> str:
    return datetime.fromtimestamp(int(ts), tz=UTC).isoformat()


def events_hash(user, item, rating, ts) -> str:
    """Hash of the canonical (time-sorted) event table: the experiment's input identity."""
    h = b"".join(np.ascontiguousarray(a).astype("<f8" if a is rating else "<i8").tobytes()
                 for a in (user, item, rating, ts))
    return sha256_bytes(h)


def compute_cutoffs(ts: np.ndarray, fractions: tuple[float, ...]) -> list[int]:
    if not np.all(ts[:-1] <= ts[1:]):
        raise DataError("events must be sorted by timestamp before splitting")
    if list(fractions) != sorted(fractions) or not all(0 < f < 1 for f in fractions):
        raise DataError(f"split fractions must be increasing and inside (0, 1): {fractions}")
    n = ts.size
    cutoffs = [int(ts[min(n - 1, int(np.floor(f * n)))]) for f in fractions]
    return cutoffs


def assign_windows(ts: np.ndarray, cutoffs: list[int]) -> np.ndarray:
    """Return a window index 0..3 (A..D) for every event."""
    return np.searchsorted(np.asarray(cutoffs, dtype=np.int64), ts, side="right")


def build_manifest(dataset_id: str, user, item, rating, ts, fractions, source_sha256: str):
    cutoffs = compute_cutoffs(ts, fractions)
    if len(set(cutoffs)) != len(cutoffs) or cutoffs != sorted(cutoffs):
        raise DataError(f"overlapping or empty windows: cutoffs {cutoffs} are not strictly "
                        "increasing (too many tied timestamps for these fractions)")
    win = assign_windows(ts, cutoffs)
    windows = {}
    for w, name in enumerate(WINDOWS):
        m = win == w
        if not m.any():
            raise DataError(f"window {name} is empty with cutoffs {cutoffs}")
        windows[name] = {
            "events": int(m.sum()),
            "users": int(np.unique(user[m]).size),
            "items": int(np.unique(item[m]).size),
            "first_ts": int(ts[m].min()),
            "last_ts": int(ts[m].max()),
            "first_utc": iso(ts[m].min()),
            "last_utc": iso(ts[m].max()),
        }
    _check_no_straddle(ts, win)
    return {
        "dataset_id": dataset_id,
        "source_sha256": source_sha256,
        "input_events_sha256": events_hash(user, item, rating, ts),
        "n_events": int(ts.size),
        "requested_fractions": list(fractions),
        "actual_fractions": [round(float((win < w + 1).mean()), 6) for w in range(3)],
        "cutoffs": {f"T{k}": c for k, c in enumerate(cutoffs)},
        "cutoffs_utc": {f"T{k}": iso(c) for k, c in enumerate(cutoffs)},
        "windows": windows,
        "locked_window": LOCKED_WINDOW,
        "rule": "A: ts<T0; B: T0<=ts<T1; C: T1<=ts<T2; D: ts>=T2; whole timestamps per window",
    }


def cutoffs_from_manifest(manifest: dict) -> list[int]:
    return [int(manifest["cutoffs"][f"T{k}"]) for k in range(3)]


def _check_no_straddle(ts: np.ndarray, win: np.ndarray) -> None:
    order = np.argsort(ts, kind="stable")
    t, w = ts[order], win[order]
    same = t[1:] == t[:-1]
    if np.any(w[1:][same] != w[:-1][same]):
        raise DataError("a timestamp group straddles two windows")
