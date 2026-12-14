"""The feed engine: Popular, For you and Tonight for one demo session, with explanations.

It calls the exact objects validation scored (TowerRetriever, PoolReranker, Popularity), so
there is no serving-only feature code. HTTP lives in api.py.

Fallbacks are explicit and labelled, never a fabricated personalized guess:
    no_likes           the viewer has not liked anything yet
    model_unavailable  no release verified at startup (degraded mode)
    timeout            personalized scoring exceeded the configured budget
    model_error        personalized scoring raised; the error is counted, not shown
"""

from __future__ import annotations

import dataclasses
import json
import time
import uuid
from concurrent.futures import ThreadPoolExecutor
from concurrent.futures import TimeoutError as FutureTimeout
from pathlib import Path

import numpy as np
import torch

from reelshift.baselines.registry import fit_baselines, fit_catalog
from reelshift.config import FIXTURE_DIR, Config
from reelshift.data.catalog import History, UserContext, user_context
from reelshift.data.prepare import Prepared, load_prepared
from reelshift.ranking.features import FEATURES, Sources
from reelshift.ranking.ranker import PoolReranker, ensemble_scorer
from reelshift.retrieval.bundle import TowerRetriever
from reelshift.retrieval.features import encode_contexts
from reelshift.serving.release import load_serving, releases_dir
from reelshift.serving.state import SessionState, StateError

MODES = ("popular", "for_you", "tonight")
FALLBACK_TEXT = {
    "no_likes": "No likes yet, so this is the popularity list, not a personalized guess.",
    "model_unavailable": "The personalized model is unavailable, so this is the popularity "
                         "list.",
    "timeout": "Personalized scoring took too long, so this is the popularity list.",
    "model_error": "Personalized scoring failed, so this is the popularity list.",
}
COL = {f: k for k, f in enumerate(FEATURES)}


def fixture_profiles() -> dict[str, dict]:
    return json.loads((FIXTURE_DIR / "demo" / "demo_profiles.json").read_text())["profiles"]


class FeedEngine:
    def __init__(self, data: str, cfg: Config, prepared: Prepared | None = None,
                 releases_root: Path | None = None):
        self.cfg, self.sv = cfg, cfg.serving
        torch.set_num_threads(int(self.sv["torch_threads"]))
        self.p = prepared or load_prepared(data)
        self.dataset = self.p.dataset_id
        self.catalog = fit_catalog(self.p, cfg)
        models, _ = fit_baselines(self.p, self.catalog, cfg)
        self.popularity, self.content, self.itemcf = (models["popularity"], models["content"],
                                                      models["itemcf"])
        self.releases_root = releases_root or releases_dir(self.dataset)
        # Only fictional profiles are offered; on MovieLens a visitor starts blank.
        prof = fixture_profiles() if self.p.is_fixture else {
            "blank": {"name": "Blank start", "blurb": "No history yet", "likes": []}}
        self.profiles = {k: v for k, v in prof.items()}
        self.profile_likes = {k: [i for i in v["likes"] if self.catalog.idx(i) is not None]
                              for k, v in prof.items()}
        self.executor = ThreadPoolExecutor(max_workers=8, thread_name_prefix="score")
        self.slow_hook = None            # tests inject latency or errors here
        self.reload()

    # ------------------------------------------------------------------ release
    def reload(self) -> dict:
        rel, status = load_serving(self.releases_root, self.catalog, self.p)
        self.release, self.status = rel, status
        self.tower = self.reranker = None
        if rel is not None:
            self.tower = TowerRetriever(self.catalog, rel.tower, rel.meta["tower_variant"])
            src = Sources(self.catalog, self.tower, self.itemcf, self.content,
                          self.popularity, int(self.cfg.tower["recent_len"]))
            fset = rel.ranker_meta["training"]["feature_set"]
            self.reranker = PoolReranker(src, rel.meta["ranker_variant"],
                                         ensemble_scorer(rel.ranker, fset), self.cfg.budget)
        return status

    def model_version(self) -> dict | None:
        if self.release is None:
            return None
        m = self.release.meta
        return {"release_id": m["release_id"], "tower_bundle": m["tower_bundle_id"],
                "ranker_bundle": m["ranker_bundle_id"], "pipeline": m["pipeline"],
                "code_revision": m["code_revision"]}

    # ------------------------------------------------------------------ inputs
    def valid_item(self, item_id: int) -> bool:
        return self.catalog.idx(item_id) is not None

    def context(self, st: SessionState) -> UserContext:
        liked = [i for i in st.liked if self.catalog.idx(i) is not None]
        ctx = user_context(self.catalog, History.from_items(liked),
                           self.cfg.max_history_positives)
        hidden = self.catalog.indices([i for i in st.hidden if self.catalog.idx(i) is not None])
        # A hide is an exclusion, not a rating and not a dislike of the whole genre.
        return dataclasses.replace(ctx, seen=np.union1d(ctx.seen, hidden).astype(np.int64))

    def item(self, j: int) -> dict:
        c = self.catalog
        return {"item_id": int(c.item_ids[j]), "title": c.titles[j], "year": c.years[j],
                "genres": c.genre_names(j)}

    def onboarding(self, limit: int, genre: str | None = None) -> list[dict]:
        order = np.argsort(self.catalog.tiebreak, kind="stable")
        if genre is not None:
            g = self._genre_index(genre)
            order = order[self.catalog.genres[order, g] > 0]
        return [dict(self.item(int(j)), popularity=int(self.catalog.pop_count[j]))
                for j in order[:limit]]

    def _genre_index(self, genre: str) -> int:
        try:
            return self.catalog.genre_vocab.index(genre)
        except ValueError:
            raise StateError(422, "unknown_genre", f"Unknown genre {genre!r}. Choose one of: "
                             f"{', '.join(self.catalog.genre_vocab)}.") from None

    # ------------------------------------------------------------------ scoring
    def _popular(self, ctx: UserContext, n: int) -> np.ndarray:
        return self.popularity.recommend(ctx.liked, ctx.seen, n).idx

    def _personal(self, ctx: UserContext, timings: dict) -> dict:
        if self.slow_hook is not None:
            self.slow_hook()
        t0 = time.perf_counter()
        tl = self.tower.recommend(ctx.liked, ctx.seen, self.cfg.budget, ctx)
        timings["retrieval"] = 1000 * (time.perf_counter() - t0)
        order, scores, pool, X = self.reranker.rank(ctx, self.cfg.budget, tl, timings)
        return {"order": pool[order], "scores": scores[order], "X": X[order]}

    def _for_you(self, ctx: UserContext, timings: dict) -> dict:
        reason = None
        if ctx.liked.size == 0:
            reason = "no_likes"
        elif self.reranker is None:
            reason = "model_unavailable"
        else:
            inner: dict = {}
            fut = self.executor.submit(self._personal, ctx, inner)
            try:
                out = fut.result(timeout=self.sv["timeout_ms"] / 1000)
                timings.update(inner)
                return dict(out, fallback=None)
            except FutureTimeout:
                reason = "timeout"
            except Exception:  # noqa: BLE001 - counted by the API; never shown raw
                reason = "model_error"
        t0 = time.perf_counter()
        order = self._popular(ctx, self.cfg.budget)
        timings["retrieval"] = 1000 * (time.perf_counter() - t0)
        return {"order": order, "scores": self.catalog.pop_count[order].astype(float),
                "X": None, "fallback": reason}

    def _contributors(self, ctx: UserContext, items: np.ndarray) -> list[int | None]:
        """For each item, the liked title (catalog index) whose removal lowers its tower
        score the most.

        This is a leave-one-out ablation of the retrieval model's input, so "More like X"
        names a title that measurably contributed. None when no removal lowers the score.
        """
        L = ctx.liked.size
        if L == 1:
            return [int(ctx.liked[0])] * items.size
        ctxs = [ctx] + [dataclasses.replace(ctx, liked=np.delete(ctx.liked, i),
                                            n_pos=max(ctx.n_pos - 1, 0)) for i in range(L)]
        feats = encode_contexts(ctxs, self.catalog.genres, self.tower.hist_len,
                                self.tower.recent_len)
        with torch.no_grad():
            U = self.tower.bundle.model.user_from(feats).numpy().astype(np.float64)
        S = U @ self.tower.bundle.item_matrix[items].astype(np.float64).T
        drop = S[0][None, :] - S[1:]
        best = np.argmax(drop, axis=0)
        return [int(ctx.liked[b]) if drop[b, c] > 1e-9 else None
                for c, b in enumerate(best)]

    # ------------------------------------------------------------------ feed
    def feed(self, st: SessionState, mode: str, k: int, genre: str | None = None,
             strength: float | None = None) -> dict:
        started = time.perf_counter()
        if mode not in MODES:
            raise StateError(422, "unknown_mode", f"mode must be one of {', '.join(MODES)}")
        if not 1 <= k <= int(self.sv["max_k"]):
            raise StateError(422, "bad_k", f"k must be between 1 and {self.sv['max_k']}")
        if mode != "tonight" and (genre is not None or strength is not None):
            raise StateError(422, "tonight_only", "genre and strength apply to Tonight only")
        if mode == "tonight":
            if genre is None:
                raise StateError(422, "genre_required", "Tonight needs a genre")
            g = self._genre_index(genre)
            a = float(self.sv["tonight_default_strength"] if strength is None else strength)
            if not np.isfinite(a) or not 0.0 <= a <= 1.0:
                raise StateError(422, "bad_strength", "strength must be a number in [0, 1]")
        ctx = self.context(st)
        timings: dict = {}
        out: dict = {"mode": mode, "k": k, "dataset": self.dataset,
                     "fixture": self.p.is_fixture, "state_version": st.version,
                     "trace_id": uuid.uuid4().hex[:16], "model_version": self.model_version(),
                     "candidates": {}, "fallback": None}

        if mode == "popular":
            t0 = time.perf_counter()
            top = self._popular(ctx, k)
            timings["retrieval"] = 1000 * (time.perf_counter() - t0)
            out["candidates"] = {"popularity": int(top.size)}
            items = [dict(self.item(int(j)), rank=r + 1, score=float(self.catalog.pop_count[j]),
                          why=self._pop_why(j), sources={"retrieval": "Popularity list, with "
                                                         "the same titles removed as For you"})
                     for r, j in enumerate(top.tolist())]
            out["backend"] = "popularity"
        else:
            fy = self._for_you(ctx, timings)
            if fy["fallback"]:
                out["fallback"] = {"reason": fy["fallback"],
                                   "message": FALLBACK_TEXT[fy["fallback"]]}
            out["backend"] = "popularity (fallback)" if fy["fallback"] else \
                f"two-tower -> learned ranker ({self.release.meta['ranker_variant']})"
            base = fy["order"]
            t0 = time.perf_counter()
            if mode == "for_you":
                top = base[:k]
                items = self._explain_for_you(ctx, fy, top)
                pop = self._popular(ctx, k)
                pos = {int(j): r + 1 for r, j in enumerate(pop.tolist())}
                for it, j in zip(items, top.tolist(), strict=True):
                    it["compare"] = {"popular_rank": pos.get(int(j))}
                out["compare"] = {"against": "popular", "overlap_at_k": len(
                    set(top.tolist()) & set(pop.tolist())),
                    "popular_ids": [int(self.catalog.item_ids[j]) for j in pop.tolist()]}
                out["candidates"] = {"two_tower" if not fy["fallback"] else "popularity":
                                     int(base.size)}
            else:
                items = self._tonight(ctx, fy, base, k, g, genre, a, out)
            timings["explain"] = 1000 * (time.perf_counter() - t0)
        out["items"] = items
        out["short"] = len(items) < k
        timings["total"] = 1000 * (time.perf_counter() - started)
        out["timings_ms"] = {n: round(v, 3) for n, v in timings.items()}
        return out

    def _pop_why(self, j: int) -> str:
        who = "fictional viewers" if self.p.is_fixture else "MovieLens raters"
        return (f"Popular: {int(self.catalog.pop_count[j])} {who} rated it 4-5 stars in the "
                "training window")

    def _explain_for_you(self, ctx, fy, top: np.ndarray) -> list[dict]:
        if fy["fallback"]:
            return [dict(self.item(int(j)), rank=r + 1, score=float(fy["scores"][r]),
                         why="Popular pick: " + self._pop_why(int(j)).split(": ", 1)[1],
                         sources={"retrieval": "Popularity fallback"})
                    for r, j in enumerate(top.tolist())]
        contrib = self._contributors(ctx, top)
        items = []
        for r, j in enumerate(top.tolist()):
            x = fy["X"][r]
            c = contrib[r]
            why = (f"More like {self.catalog.title(c)}" if c is not None
                   else "Fits your likes as a whole (no single like stands out)")
            items.append(dict(
                self.item(int(j)), rank=r + 1, score=round(float(fy["scores"][r]), 6), why=why,
                sources={"retrieval": f"Two-tower candidate #{int(x[COL['tower_rank']])} of "
                                      f"{fy['order'].size}",
                         "ranking": "Ordered by the learned ranker (XGBoost)",
                         "because_of": None if c is None else int(self.catalog.item_ids[c])},
                signals={"tower_rank": int(x[COL["tower_rank"]]),
                         "popularity_rank": int(x[COL["pop_rank"]]),
                         "recent_genre_affinity": round(float(x[COL["recent_genre_aff"]]), 3)}))
        return items

    def _tonight(self, ctx, fy, base, k, g, genre, a, out) -> list[dict]:
        usual = base[:k]
        usual_rank = {int(j): r + 1 for r, j in enumerate(base.tolist())}
        out["tonight"] = {"genre": genre, "strength": a}
        if a == 0.0:
            top = usual                 # exact original list: identical IDs and order
            added = np.zeros(0, dtype=np.int64)
        else:
            excluded = np.zeros(self.catalog.n_items, dtype=bool)
            excluded[ctx.seen] = True
            excluded[base] = True
            pop_order = np.argsort(self.catalog.tiebreak, kind="stable")
            extra = pop_order[(self.catalog.genres[pop_order, g] > 0) & ~excluded[pop_order]]
            added = extra[:int(self.sv["tonight_genre_list"])]
            cand = np.concatenate([base, added])
            n = base.size
            rank_score = np.concatenate([1.0 - np.arange(n) / n, np.zeros(added.size)])
            match = (self.catalog.genres[cand, g] > 0).astype(float)
            score = (1 - a) * rank_score + a * match
            top = cand[np.lexsort((np.arange(cand.size), -score))][:k]
        out["candidates"] = {("two_tower" if not fy["fallback"] else "popularity"):
                             int(base.size), f"{genre} list": int(added.size)}
        usual_set = {int(j): r + 1 for r, j in enumerate(usual.tolist())}
        personal = {}
        if not fy["fallback"]:
            in_pool = [j for j in top.tolist() if j in usual_rank]
            if in_pool:
                for j, c in zip(in_pool, self._contributors(ctx, np.asarray(in_pool)),
                                strict=True):
                    personal[j] = c
        items = []
        for r, j in enumerate(top.tolist()):
            ur = usual_rank.get(int(j))
            has = bool(self.catalog.genres[j, g] > 0)
            if ur is None:
                why = (f"New for tonight: from the {genre} list (not among your usual "
                       f"{base.size} candidates)")
            elif int(j) in usual_set and ur == r + 1:
                why = f"Same place as in your usual feed (#{ur})"
            elif ur > k:
                why = f"Up from #{ur} in your usual feed: {genre} match (strength {a:.2f})"
            else:
                why = f"In your usual top {k} (#{ur})" + (f"; {genre} match" if has else "")
            c = personal.get(int(j))
            items.append(dict(self.item(int(j)), rank=r + 1, why=why,
                              compare={"usual_rank": ur, "in_usual_top_k": int(j) in usual_set},
                              sources={"retrieval": ("Tonight genre list" if ur is None else
                                                     "Your usual candidates"),
                                       "tonight": f"(1 - a) x rank score + a x {genre} match, "
                                                  f"a = {a:.2f}",
                                       "because_of": None if c is None else
                                       int(self.catalog.item_ids[c])},
                              genre_match=has))
        out["compare"] = {"against": "for_you", "overlap_at_k": len(
            set(top.tolist()) & set(usual.tolist())), "new_to_top_k": sum(
            1 for j in top.tolist() if j not in usual_set)}
        return items
