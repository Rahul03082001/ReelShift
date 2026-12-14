"""Command-line recommendation trace for fictional demo profiles (fixture mode).

This is the Milestone 0/1 demo: it shows a deterministic feed with scores, sources and
exclusions using exactly the functions the offline evaluation uses. The interactive
API and web UI arrive in Milestone 4.
"""

from __future__ import annotations

import json

import numpy as np

from reelshift.baselines.hybrid import describe_provenance
from reelshift.baselines.registry import fit_baselines, fit_catalog
from reelshift.config import FIXTURE_DIR, Config, code_revision, seed_everything
from reelshift.data.catalog import History, model_inputs
from reelshift.data.prepare import prepare
from reelshift.data.split import iso


def load_profiles() -> dict:
    return json.loads((FIXTURE_DIR / "demo" / "demo_profiles.json").read_text())["profiles"]


def _table(catalog, models, rl, liked, title: str, k: int) -> list[str]:
    hybrid = models["hybrid"]
    lines = [f"  {title}"]
    if rl.fallback:
        lines.append("  (no history: explained popularity fallback, not a personalized guess)")
    for rank, j in enumerate(rl.top(k).tolist(), start=1):
        prov = rl.provenance[rank - 1] if rl.provenance else {}
        why = (hybrid.explain(liked, j, prov) if rl.method == "hybrid"
               else models[rl.method].explain(liked, j))
        genres = "|".join(catalog.genre_names(j)) or "no genres"
        lines.append(f"  {rank:>2}. {catalog.title(j):<36} {genres:<28} "
                     f"score {rl.scores[rank - 1]:.4f}")
        lines.append(f"      why: {why}" + (f"   [{describe_provenance(prov)}]"
                                              if rl.method == "hybrid" else ""))
    return lines


def run_demo(cfg: Config, only: str | None = None) -> str:
    seed_everything(cfg.seed)
    p = prepare("fixture", cfg, write=False)
    catalog = fit_catalog(p, cfg)
    models, info = fit_baselines(p, catalog, cfg)
    out = [
        "ReelShift demo - FIXTURE MODE (original fictional data, not MovieLens)",
        f"Backend: baselines fit on window A only (before {iso(p.cutoffs[0])}); "
        f"catalog {catalog.n_items} titles; code {code_revision()}",
        "",
    ]
    profiles = load_profiles()
    names = [only] if only else list(profiles)
    feeds: dict[str, list[int]] = {}
    for key in names:
        if key not in profiles:
            raise SystemExit(f"unknown profile {key!r}; choose from {', '.join(profiles)}")
        prof = profiles[key]
        hist = History.from_items(prof["likes"])
        liked, seen = model_inputs(catalog, hist, cfg.max_history_positives)
        out.append(f"== {prof['name']}: {prof['blurb']} ==")
        if liked.size:
            out.append("  Likes (newest first): " + ", ".join(catalog.title(i) for i in liked))
        out.append(f"  Excluded before ranking: {seen.size} already-seen titles")
        rl = models["hybrid"].recommend(liked, seen, cfg.budget)
        out += _table(catalog, models, rl, liked, "For you (hybrid: item-CF + genre + "
                      "popularity, reciprocal rank fusion)", cfg.k)
        if not rl.fallback:
            pop = models["popularity"].recommend(liked, seen, cfg.budget)
            out += _table(catalog, models, pop, liked, "Popular (same exclusions)", cfg.k)
            overlap = len(set(rl.top(cfg.k).tolist()) & set(pop.top(cfg.k).tolist()))
            out.append(f"  Overlap@{cfg.k} with Popular: {overlap}/{cfg.k}. Candidate union "
                       f"{rl.stats['union_size']}; supported candidates per source "
                       f"{rl.stats['source_supplied']}")
        feeds[key] = rl.top(cfg.k).tolist()
        out.append("")
    if "nova" in feeds and "juno" in feeds:
        shared = len(set(feeds["nova"]) & set(feeds["juno"]))
        out.append(f"Nova vs Juno: {shared}/{cfg.k} titles shared between their top {cfg.k}.")
    if not only:
        # Exhausted catalog: a viewer who has seen everything but three titles.
        keep = set(np.argsort(catalog.tiebreak)[-3:].tolist())
        everything = [int(catalog.item_ids[j]) for j in range(catalog.n_items) if j not in keep]
        hist = History.from_items(everything[:5], seen_extra=everything)
        liked, seen = model_inputs(catalog, hist, cfg.max_history_positives)
        rl = models["hybrid"].recommend(liked, seen, cfg.budget)
        out.append(f"Exhausted catalog: {seen.size} seen of {catalog.n_items}; feed returns "
                   f"{len(rl)} titles (honest short list): "
                   + ", ".join(catalog.title(j) for j in rl.idx))
    return "\n".join(out)
