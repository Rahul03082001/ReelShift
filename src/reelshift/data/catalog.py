"""Frozen catalog and point-in-time viewer histories.

Everything learned globally (item map, genre vocabulary, popularity, tie-break order)
comes from window A only. The catalog is frozen to movies with at least one A rating.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from reelshift.data.movielens import Movie


@dataclass
class Catalog:
    item_ids: np.ndarray          # external IDs, ascending; position = contiguous index
    titles: list[str]
    years: list[int | None]
    genre_vocab: list[str]
    genres: np.ndarray            # (n_items, n_genres) binary multi-hot
    pop_count: np.ndarray         # distinct A viewers whose latest A rating was positive
    tiebreak: np.ndarray          # 0 = most popular; order by (pop_count desc, item_id asc)
    fit_max_ts: int               # latest timestamp used to fit; must be < T0
    _index: dict[int, int]

    @property
    def n_items(self) -> int:
        return int(self.item_ids.size)

    def idx(self, item_id: int) -> int | None:
        return self._index.get(int(item_id))

    def indices(self, item_ids) -> np.ndarray:
        out = [self._index[i] for i in item_ids if i in self._index]
        return np.asarray(out, dtype=np.int64)

    def title(self, idx: int) -> str:
        return self.titles[idx]

    def genre_names(self, idx: int) -> list[str]:
        return [g for g, on in zip(self.genre_vocab, self.genres[idx], strict=True) if on]


def latest_per_pair(user, item, rating, ts):
    """Latest known rating per (user, item); ties on time are impossible after validation."""
    order = np.lexsort((ts, item, user))
    u, i, r, t = user[order], item[order], rating[order], ts[order]
    last = np.ones(u.size, dtype=bool)
    last[:-1] = (u[1:] != u[:-1]) | (i[1:] != i[:-1])
    return u[last], i[last], r[last], t[last]


def build_catalog(movies: dict[int, Movie], user, item, rating, ts, t0: int,
                  positive_threshold: int) -> Catalog:
    a = ts < t0
    if not a.any():
        raise ValueError("window A is empty; cannot build a catalog")
    u, i, r, t = latest_per_pair(user[a], item[a], rating[a], ts[a])
    item_ids = np.unique(i)
    index = {int(x): k for k, x in enumerate(item_ids)}
    vocab = sorted({g for x in item_ids for g in movies[int(x)].genres})
    gpos = {g: k for k, g in enumerate(vocab)}
    G = np.zeros((item_ids.size, len(vocab)), dtype=np.float64)
    for k, x in enumerate(item_ids):
        for g in movies[int(x)].genres:
            G[k, gpos[g]] = 1.0
    pos = r >= positive_threshold
    pop = np.zeros(item_ids.size, dtype=np.int64)
    np.add.at(pop, np.searchsorted(item_ids, i[pos]), 1)
    order = np.lexsort((item_ids, -pop))          # pop desc, then item id asc
    tiebreak = np.empty(item_ids.size, dtype=np.int64)
    tiebreak[order] = np.arange(item_ids.size)
    return Catalog(
        item_ids=item_ids,
        titles=[movies[int(x)].title for x in item_ids],
        years=[movies[int(x)].year for x in item_ids],
        genre_vocab=vocab,
        genres=G,
        pop_count=pop,
        tiebreak=tiebreak,
        fit_max_ts=int(ts[a].max()),
        _index=index,
    )


@dataclass(frozen=True)
class History:
    """What a viewer had rated strictly before `decision_ts`."""

    decision_ts: int | None
    seen: frozenset[int]             # every previously rated item, low ratings included
    positives: tuple[int, ...]       # latest rating >= threshold, most recent first
    max_ts: int | None               # latest timestamp in the history (leakage check)
    negatives: tuple[int, ...] = ()  # latest rating <= low_rating_max, most recent first

    @staticmethod
    def empty(decision_ts: int | None = None) -> History:
        return History(decision_ts, frozenset(), (), None)

    @staticmethod
    def from_items(liked: list[int], seen_extra: list[int] = (),
                   disliked: list[int] = ()) -> History:
        """A hand-built profile (demo session). Lists are given oldest -> newest."""
        return History(None, frozenset(liked) | frozenset(seen_extra) | frozenset(disliked),
                       tuple(reversed(liked)), None, tuple(reversed(disliked)))


def history_from_state(latest: dict[int, tuple[float, int]], decision_ts: int | None,
                       positive_threshold: int, low_rating_max: int = 2) -> History:
    """`latest` maps item -> (latest rating, its timestamp), all strictly before decision.

    Order is (timestamp desc, item ID asc). The training feature builder reproduces exactly
    this order, which is what makes train/serve parity testable.
    """
    pos = [(t, it) for it, (r, t) in latest.items() if r >= positive_threshold]
    neg = [(t, it) for it, (r, t) in latest.items() if r <= low_rating_max]
    pos.sort(key=lambda x: (-x[0], x[1]))  # most recent first; deterministic tie order
    neg.sort(key=lambda x: (-x[0], x[1]))
    max_ts = max((t for _, t in latest.values()), default=None)
    return History(decision_ts, frozenset(latest), tuple(it for _, it in pos), max_ts,
                   tuple(it for _, it in neg))


@dataclass(frozen=True)
class UserContext:
    """Everything any recommender may read about a viewer at decision time.

    Built by `user_context` at serving/evaluation time and by the two-tower training
    loop for every training row, so both paths feed the model identical inputs.
    """

    liked: np.ndarray      # catalog indices of positives, newest first, capped
    seen: np.ndarray       # catalog indices to exclude (full history, never capped)
    disliked: np.ndarray   # catalog indices with a low latest rating
    n_rated: int           # distinct items rated before the decision (any catalog)
    n_pos: int             # positives before the decision (any catalog)


def user_context(catalog: Catalog, history: History, max_positives: int) -> UserContext:
    liked, seen = model_inputs(catalog, history, max_positives)
    disliked = catalog.indices(history.negatives)
    return UserContext(liked, seen, disliked, len(history.seen), len(history.positives))


def model_inputs(catalog: Catalog, history: History, max_positives: int):
    """(liked catalog indices, newest first, capped) and (all seen catalog indices)."""
    liked = [catalog.idx(x) for x in history.positives]
    liked = np.asarray([x for x in liked if x is not None][:max_positives], dtype=np.int64)
    seen = catalog.indices(sorted(history.seen))
    return liked, seen
