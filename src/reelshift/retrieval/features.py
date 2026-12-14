"""Training rows for the two-tower model, and the one feature encoder both paths share.

A training row is one (viewer, timestamp group) inside window A that contains at least one
positive rating and has at least one earlier positive. Its features come only from events
strictly before the group's timestamp: never the target, never same-second events, never
anything later. Rows are stored as offsets into per-viewer arrays, so no prefix is ever
materialised as its own array.

Both training rows and evaluation decisions become a `UserContext`, which `encode_contexts`
turns into tensors. One encoder for both paths is what makes train/serve parity checkable.
"""

from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np
import torch

from reelshift.config import Config
from reelshift.data.catalog import Catalog, UserContext
from reelshift.data.movielens import DataError
from reelshift.data.prepare import Prepared

FEATURE_SCHEMA = ("user-v1: hist[L] newest-first catalog idx+2 (0=pad, 1=unk reserved) | "
                  "recent[R] = first R of hist | disliked-genre mean[G] | "
                  "log1p(n_pos), log1p(n_rated)")
PAD, UNK, OFFSET = 0, 1, 2
_EMPTY = np.zeros(0, dtype=np.int64)


def encode_contexts(ctxs: list[UserContext], genres: np.ndarray, hist_len: int,
                    recent_len: int) -> dict[str, torch.Tensor]:
    B, G = len(ctxs), genres.shape[1]
    hist = np.zeros((B, hist_len), dtype=np.int64)
    recent = np.zeros((B, recent_len), dtype=np.int64)
    neg = np.zeros((B, G), dtype=np.float32)
    counts = np.zeros((B, 2), dtype=np.float32)
    for b, c in enumerate(ctxs):
        h = c.liked[:hist_len]
        hist[b, :h.size] = h + OFFSET
        r = c.liked[:recent_len]
        recent[b, :r.size] = r + OFFSET
        if c.disliked.size:
            neg[b] = genres[c.disliked].mean(axis=0)
        counts[b] = (np.log1p(c.n_pos), np.log1p(c.n_rated))
    return {"hist": torch.from_numpy(hist), "recent": torch.from_numpy(recent),
            "neg_genre": torch.from_numpy(neg), "counts": torch.from_numpy(counts)}


@dataclass
class TrainRows:
    """Per-viewer event arrays (window A) plus training rows as offsets into them."""

    # Per-viewer arrays, each viewer's slice sorted by (ts asc, item desc), so a reversed
    # prefix is (ts desc, item asc): exactly the serving order of History.positives.
    pos_items: np.ndarray
    pos_ts: np.ndarray
    pos_off: np.ndarray
    low_items: np.ndarray
    low_off: np.ndarray
    all_items: np.ndarray
    all_off: np.ndarray
    # Rows
    row_user: np.ndarray
    row_ts: np.ndarray
    row_pos_end: np.ndarray     # number of earlier positives
    row_low_end: np.ndarray     # number of earlier low ratings
    row_n_rated: np.ndarray     # earlier distinct rated items
    grp_off: np.ndarray         # row i's positives are grp_items[grp_off[i]:grp_off[i+1]]
    grp_items: np.ndarray
    first_ts: np.ndarray        # first A rating time per catalog item (availability)
    genres: np.ndarray          # catalog.genres: the exact array serving encodes with
    stats: dict = field(default_factory=dict)

    @property
    def n_rows(self) -> int:
        return int(self.row_user.size)

    def context(self, i: int, hist_len: int) -> UserContext:
        u, e = self.row_user[i], self.row_pos_end[i]
        o = self.pos_off[u]
        liked = self.pos_items[o + max(0, e - hist_len):o + e][::-1].copy()
        lo = self.low_off[u]
        disliked = self.low_items[lo:lo + self.row_low_end[i]][::-1].copy()
        return UserContext(liked, _EMPTY, disliked, int(self.row_n_rated[i]), int(e))

    def group(self, i: int) -> np.ndarray:
        return self.grp_items[self.grp_off[i]:self.grp_off[i + 1]]

    def prior_positives(self, i: int) -> np.ndarray:
        o = self.pos_off[self.row_user[i]]
        return self.pos_items[o:o + self.row_pos_end[i]]

    def prior_seen(self, i: int) -> np.ndarray:
        u = self.row_user[i]
        o = self.all_off[u]
        return self.all_items[o:o + self.row_n_rated[i]]


def build_rows(p: Prepared, catalog: Catalog, cfg: Config) -> TrainRows:
    t0 = p.cutoffs[0]
    a = p.ts < t0
    u, it, r, t = p.user[a], p.item[a], p.rating[a], p.ts[a]
    if t.max() >= t0:
        raise AssertionError("training rows reach T0")
    idx = np.searchsorted(catalog.item_ids, it)
    if not np.array_equal(catalog.item_ids[idx], it):
        raise AssertionError("window-A item outside the frozen catalog")
    order = np.lexsort((-it, t, u))  # viewer, then time asc, then item desc
    u, idx, r, t = u[order], idx[order], r[order], t[order]
    pair = u.astype(np.int64) * (catalog.n_items + 1) + idx
    if np.unique(pair).size != pair.size:
        raise DataError("window A contains re-ratings of the same (user, item); training rows "
                        "assume one rating per pair (true for MovieLens and the fixture)")
    first_ts = np.full(catalog.n_items, np.iinfo(np.int64).max, dtype=np.int64)
    np.minimum.at(first_ts, idx, t)

    pos = r >= cfg.positive_threshold
    low = r <= cfg.low_rating_max
    bounds = np.r_[0, np.flatnonzero(u[1:] != u[:-1]) + 1, u.size]
    n_users = bounds.size - 1
    pos_items, pos_ts, low_items, all_items = [], [], [], []
    pos_off, low_off, all_off = [0], [0], [0]
    row_user, row_ts, row_pe, row_le, row_nr, grp_items, grp_len = [], [], [], [], [], [], []
    skipped = {"groups_without_positive": 0, "groups_without_prior_positive": 0}
    for k in range(n_users):
        s, e = bounds[k], bounds[k + 1]
        ti, ii, pi, li = t[s:e], idx[s:e], pos[s:e], low[s:e]
        pts = ti[pi]
        lts = ti[li]
        pos_items.append(ii[pi])
        pos_ts.append(pts)
        low_items.append(ii[li])
        all_items.append(ii)
        gstart = np.r_[0, np.flatnonzero(ti[1:] != ti[:-1]) + 1]
        gend = np.r_[gstart[1:], ti.size]
        for gs, ge in zip(gstart, gend, strict=True):
            gt = ti[gs]
            gp = ii[gs:ge][pi[gs:ge]]
            if gp.size == 0:
                skipped["groups_without_positive"] += 1
                continue
            n_prior_pos = int(np.searchsorted(pts, gt, side="left"))
            if n_prior_pos == 0:
                skipped["groups_without_prior_positive"] += 1
                continue
            row_user.append(k)
            row_ts.append(gt)
            row_pe.append(n_prior_pos)
            row_le.append(int(np.searchsorted(lts, gt, side="left")))
            row_nr.append(int(gs))  # events before the group = distinct items (no re-ratings)
            grp_items.append(np.sort(gp))
            grp_len.append(gp.size)
        pos_off.append(pos_off[-1] + int(pi.sum()))
        low_off.append(low_off[-1] + int(li.sum()))
        all_off.append(all_off[-1] + int(e - s))
    cat = lambda xs: np.concatenate(xs) if xs else _EMPTY  # noqa: E731
    tr = TrainRows(
        pos_items=cat(pos_items), pos_ts=cat(pos_ts), pos_off=np.asarray(pos_off),
        low_items=cat(low_items), low_off=np.asarray(low_off),
        all_items=cat(all_items), all_off=np.asarray(all_off),
        row_user=np.asarray(row_user, dtype=np.int64),
        row_ts=np.asarray(row_ts, dtype=np.int64),
        row_pos_end=np.asarray(row_pe, dtype=np.int64),
        row_low_end=np.asarray(row_le, dtype=np.int64),
        row_n_rated=np.asarray(row_nr, dtype=np.int64),
        grp_off=np.r_[0, np.cumsum(grp_len)].astype(np.int64),
        grp_items=cat(grp_items),
        first_ts=first_ts,
        genres=catalog.genres,
    )
    tr.stats = {"window": "A", "viewers": n_users, "events": int(u.size),
                "rows": tr.n_rows, "skipped": skipped,
                "row_group_positives_mean": round(float(np.mean(grp_len)), 3) if grp_len else 0}
    return tr


def negative_mask(tr: TrainRows, rows: np.ndarray, targets: np.ndarray,
                  n_items: int) -> tuple[np.ndarray, dict]:
    """True = do not use as a negative for that row. The diagonal (the positive) is kept.

    Masked: the same item appearing twice in the batch, other positives from the row's own
    timestamp group, items the viewer already liked, and items not yet rated by anyone at
    the row's timestamp. Nothing here looks at future labels.
    """
    B = rows.size
    dup = targets[None, :] == targets[:, None]
    keys = []
    for b, i in enumerate(rows):
        known = np.concatenate([tr.group(i), tr.prior_positives(i)])
        keys.append(b * n_items + known)
    keys = np.concatenate(keys) if keys else _EMPTY
    cand = (np.arange(B)[:, None] * n_items + targets[None, :]).ravel()
    known = np.isin(cand, keys).reshape(B, B)
    unavailable = tr.first_ts[targets][None, :] > tr.row_ts[rows][:, None]
    mask = dup | known | unavailable
    np.fill_diagonal(mask, False)
    valid_negs = (~mask).sum(axis=1) - 1
    return mask, {"masked_dup": int(dup.sum() - B), "masked_known": int(known.sum()),
                  "masked_unavailable": int(unavailable.sum()),
                  "rows_without_negatives": int((valid_negs == 0).sum())}


def target_log_q(tr: TrainRows, rows: np.ndarray, n_items: int) -> np.ndarray:
    """log of each item's probability of being a batch target under our sampling.

    One target is drawn uniformly from each row's group positives, so an item's sampling
    probability is sum(1/|group|) over the rows containing it, divided by the row count.
    """
    q = np.zeros(n_items)
    for i in rows:
        g = tr.group(i)
        q[g] += 1.0 / g.size
    q /= max(rows.size, 1)
    floor = q[q > 0].min() if (q > 0).any() else 1.0
    return np.log(np.where(q > 0, q, floor))
