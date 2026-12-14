"""Exactly one primary evaluation decision per viewer per window.

For a window W, walk each viewer's timestamp groups in time order. The decision is the
first group inside W at which the viewer already has >= `min_prior_items` distinct rated
items and >= `min_prior_positives` positives in the frozen catalog, judged *only* from
strictly earlier events. Every event in the decision group is held out together.

Targets are distinct eligible items whose first rating in the next `horizon_groups`
timestamp groups (starting at the decision group, never crossing the end of W) is
positive. Seen items are excluded; positives outside the frozen catalog are counted
separately. We never move to a later group to find hits.

Cold decisions are the first-ever group of viewers whose history starts inside W.
"""

from __future__ import annotations

from collections import Counter
from dataclasses import dataclass, field

import numpy as np

from reelshift.config import Config
from reelshift.data.catalog import Catalog, History, history_from_state
from reelshift.data.prepare import Prepared
from reelshift.data.split import LOCKED_WINDOW, WINDOWS


class LockedWindowError(PermissionError):
    pass


@dataclass(frozen=True)
class Decision:
    user: int                    # internal only; never written to public reports
    window: str
    cohort: str                  # "primary" or "cold"
    decision_ts: int
    history: History
    targets: frozenset[int]      # catalog indices
    horizon_groups: int          # groups actually available (<= configured horizon)
    excluded_seen_positives: int
    excluded_outside_catalog_positives: int


@dataclass
class DecisionSet:
    window: str
    primary: list[Decision] = field(default_factory=list)
    cold: list[Decision] = field(default_factory=list)
    log: dict = field(default_factory=dict)

    @property
    def evaluable(self) -> list[Decision]:
        return [d for d in self.primary if d.targets]

    @property
    def cold_evaluable(self) -> list[Decision]:
        return [d for d in self.cold if d.targets]


BUCKETS = ("0", "1-4", "5-19", "20+")


def history_bucket(n_positives: int) -> str:
    if n_positives == 0:
        return "0"
    if n_positives <= 4:
        return "1-4"
    if n_positives <= 19:
        return "5-19"
    return "20+"


def _targets(groups, start, win_of_group, w, catalog, seen, cfg):
    first: dict[int, float] = {}
    used = 0
    for g in range(start, len(groups)):
        if used == cfg.horizon_groups or win_of_group[g] != w:
            break
        used += 1
        for item, rating in groups[g][1]:
            first.setdefault(item, rating)
    targets, ex_seen, ex_out = set(), 0, 0
    for item, rating in first.items():
        if rating < cfg.positive_threshold:
            continue
        if item in seen:
            ex_seen += 1
        elif catalog.idx(item) is None:
            ex_out += 1
        else:
            targets.add(catalog.idx(item))
    return frozenset(targets), used, ex_seen, ex_out


def build_decisions(p: Prepared, catalog: Catalog, cfg: Config, window: str,
                    allow_locked: bool = False) -> DecisionSet:
    if window not in WINDOWS[1:]:
        raise ValueError(f"decisions exist only for B, C, D; got {window!r}")
    if window == LOCKED_WINDOW and not allow_locked:
        raise LockedWindowError("window D is the locked test set; it is only opened by the "
                                "final-test command with explicit confirmation")
    w = WINDOWS.index(window)
    win = p.window
    order = np.lexsort((p.item, p.ts, p.user))
    u, it, r, t, wi = p.user[order], p.item[order], p.rating[order], p.ts[order], win[order]
    bounds = np.r_[0, np.flatnonzero(u[1:] != u[:-1]) + 1, u.size]

    out = DecisionSet(window)
    window_users = 0
    never_eligible = 0
    for b in range(bounds.size - 1):
        lo, hi = bounds[b], bounds[b + 1]
        uw = wi[lo:hi]
        if not np.any(uw == w):
            continue
        window_users += 1
        # Timestamp groups for this viewer.
        ts_u = t[lo:hi]
        gstarts = np.r_[0, np.flatnonzero(ts_u[1:] != ts_u[:-1]) + 1]
        gends = np.r_[gstarts[1:], ts_u.size]
        groups = [(int(ts_u[s]), list(zip(it[lo + s:lo + e].tolist(),
                                          r[lo + s:lo + e].tolist(), strict=True)))
                  for s, e in zip(gstarts, gends, strict=True)]
        win_of_group = uw[gstarts]
        latest: dict[int, tuple[float, int]] = {}
        n_pos_cat = 0  # positives in the frozen catalog, maintained incrementally
        found = False
        for g, (gts, events) in enumerate(groups):
            gw = win_of_group[g]
            if gw > w or found:
                break
            if gw == w:
                if g == 0:  # first-ever group falls inside W: cold decision
                    tg, used, xs, xo = _targets(groups, g, win_of_group, w, catalog,
                                                frozenset(), cfg)
                    out.cold.append(Decision(int(u[lo]), window, "cold", gts,
                                             History.empty(gts), tg, used, xs, xo))
                if len(latest) >= cfg.min_prior_items and \
                        n_pos_cat >= cfg.min_prior_positives:
                    hist = history_from_state(latest, gts, cfg.positive_threshold,
                                              cfg.low_rating_max)
                    if hist.max_ts is not None and hist.max_ts >= gts:
                        raise AssertionError("leakage: history reaches decision time")
                    tg, used, xs, xo = _targets(groups, g, win_of_group, w, catalog,
                                                hist.seen, cfg)
                    out.primary.append(Decision(int(u[lo]), window, "primary", gts, hist,
                                                tg, used, xs, xo))
                    found = True
                    continue
            for item, rating in events:  # update state only after the decision check
                in_cat = catalog.idx(item) is not None
                prev = latest.get(item)
                if in_cat and prev is not None and prev[0] >= cfg.positive_threshold:
                    n_pos_cat -= 1
                if in_cat and rating >= cfg.positive_threshold:
                    n_pos_cat += 1
                latest[item] = (rating, gts)
        if not found:
            never_eligible += 1

    ev = out.evaluable
    buckets = Counter(history_bucket(_n_cat_pos(d, catalog)) for d in ev)
    out.log = {
        "window": window,
        "window_users": window_users,
        "primary_decisions": len(out.primary),
        "evaluable_decisions": len(ev),
        "primary_zero_eligible_targets": len(out.primary) - len(ev),
        "window_users_without_primary_decision": never_eligible,
        "cold_decisions": len(out.cold),
        "cold_evaluable_decisions": len(out.cold_evaluable),
        "fraction_evaluable": round(len(ev) / window_users, 6) if window_users else None,
        "fraction_no_history": round(len(out.cold) / window_users, 6) if window_users else None,
        "targets_total": int(sum(len(d.targets) for d in ev)),
        "targets_per_evaluable_decision_mean": round(
            float(np.mean([len(d.targets) for d in ev])), 4) if ev else None,
        "excluded_positives_seen": int(sum(d.excluded_seen_positives for d in out.primary)),
        "excluded_positives_outside_catalog": int(
            sum(d.excluded_outside_catalog_positives for d in out.primary)),
        "horizon_groups_available": dict(sorted(Counter(d.horizon_groups
                                                        for d in out.primary).items())),
        "evaluable_by_prior_positives": {b: buckets[b] for b in BUCKETS if b in buckets},
    }
    return out


def _n_cat_pos(d: Decision, catalog: Catalog) -> int:
    return sum(1 for x in d.history.positives if catalog.idx(x) is not None)
