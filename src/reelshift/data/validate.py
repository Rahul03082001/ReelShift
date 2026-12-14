"""Validation, de-duplication and canonical ordering of raw ratings."""

from __future__ import annotations

from collections import Counter
from dataclasses import dataclass, field

import numpy as np

from reelshift.data.movielens import DataError, Movie, RawData, Rejection


@dataclass
class CleanData:
    movies: dict[int, Movie]
    user: np.ndarray  # all arrays sorted by (ts, user, item): time order, never file order
    item: np.ndarray
    rating: np.ndarray
    ts: np.ndarray
    raw_rating_rows: int
    raw_movie_rows: int
    rejections: list[Rejection] = field(default_factory=list)
    duplicates_removed: int = 0

    @property
    def n_events(self) -> int:
        return int(self.user.size)

    def rejection_counts(self) -> dict[str, int]:
        return dict(sorted(Counter(r.reason for r in self.rejections).items()))


def validate(raw: RawData, allowed_ratings: tuple[float, ...]) -> CleanData:
    rejections = list(raw.rejections)

    # Movies: identical duplicate rows collapse; conflicting duplicates are rejected outright.
    by_id: dict[int, list[Movie]] = {}
    for m in raw.movies:
        by_id.setdefault(m.item_id, []).append(m)
    movies: dict[int, Movie] = {}
    for item_id, rows in by_id.items():
        if all(r == rows[0] for r in rows):
            movies[item_id] = rows[0]
        else:
            rejections.append(Rejection("movies.dat", 0, "conflicting_movie_rows", str(item_id)))
    if not movies:
        raise DataError("no valid movies after validation")

    u, i, r, t, ln = raw.user, raw.item, raw.rating, raw.ts, raw.line
    keep = np.ones(u.size, dtype=bool)

    def reject(mask: np.ndarray, reason: str) -> None:
        for n in ln[mask & keep]:
            rejections.append(Rejection("ratings.dat", int(n), reason))
        keep[mask] = False

    allowed = np.asarray(allowed_ratings, dtype=np.float64)
    lo, hi = allowed.min(), allowed.max()
    reject((r < lo) | (r > hi), "rating_out_of_range")
    reject(~np.isin(r, allowed), "rating_invalid_step")
    reject((u <= 0) | (i <= 0), "invalid_id")
    reject(t < 0, "invalid_timestamp")
    reject(~np.isin(i, np.fromiter(movies.keys(), dtype=np.int64)), "unknown_item")

    u, i, r, t, ln = u[keep], i[keep], r[keep], t[keep], ln[keep]

    # Exact duplicates (same user, item, rating, timestamp) are removed deterministically.
    order = np.lexsort((ln, r, t, i, u))
    u, i, r, t, ln = u[order], i[order], r[order], t[order], ln[order]
    same_key = np.zeros(u.size, dtype=bool)
    same_key[1:] = (u[1:] == u[:-1]) & (i[1:] == i[:-1]) & (t[1:] == t[:-1])
    exact_dup = same_key.copy()
    exact_dup[1:] &= r[1:] == r[:-1]
    duplicates_removed = int(exact_dup.sum())
    u, i, r, t, ln = u[~exact_dup], i[~exact_dup], r[~exact_dup], t[~exact_dup], ln[~exact_dup]

    # Conflicts: one (user, item, timestamp) with different ratings. Reject every row of
    # the key and log it; never cherry-pick one of the ratings.
    same_key = np.zeros(u.size, dtype=bool)
    same_key[1:] = (u[1:] == u[:-1]) & (i[1:] == i[:-1]) & (t[1:] == t[:-1])
    conflict = same_key.copy()
    conflict[:-1] |= same_key[1:]
    for n in ln[conflict]:
        rejections.append(Rejection("ratings.dat", int(n), "conflicting_rating_same_timestamp"))
    u, i, r, t = u[~conflict], i[~conflict], r[~conflict], t[~conflict]

    if u.size == 0:
        raise DataError("no valid ratings after validation")

    order = np.lexsort((i, u, t))  # canonical: time, then user, then item
    return CleanData(
        movies=dict(sorted(movies.items())),
        user=u[order],
        item=i[order],
        rating=r[order],
        ts=t[order],
        raw_rating_rows=raw.raw_rating_rows,
        raw_movie_rows=raw.raw_movie_rows,
        rejections=rejections,
        duplicates_removed=duplicates_removed,
    )
