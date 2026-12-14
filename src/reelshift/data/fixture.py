"""Deterministic generator for the original, fictional demo fixture.

Every title, viewer and rating here is invented. The fixture exists so the pipeline,
tests and demo run without MovieLens. Its metrics are a pipeline check, never a
research result.

Built-in edge cases: behaviour clusters, overlapping tastes, taste shifts, multi-genre
items, a movie with no genres, a Latin-1 title, viewers who start late (zero history in
validation), a viewer with no positive ratings, exact duplicate rows, tied timestamps,
and a movie that is first rated after the training cutoff.
"""

from __future__ import annotations

import json
from datetime import UTC, datetime
from pathlib import Path

import numpy as np

from reelshift.config import FIXTURE_DIR

SEED = 42
N_MOVIES = 240
N_USERS = 1200
PERIOD_START = int(datetime(2000, 1, 1, tzinfo=UTC).timestamp())
PERIOD_END = int(datetime(2003, 1, 1, tzinfo=UTC).timestamp())

CLUSTERS = {
    "scifi": {"Sci-Fi": 1.0, "Action": 0.6, "Adventure": 0.6, "Fantasy": 0.3},
    "comedy": {"Comedy": 1.0, "Romance": 0.6, "Animation": 0.3},
    "drama": {"Drama": 1.0, "Romance": 0.5, "War": 0.5, "Crime": 0.3},
    "dark": {"Horror": 1.0, "Thriller": 0.8, "Mystery": 0.6, "Crime": 0.5},
    "family": {"Animation": 1.0, "Children's": 1.0, "Fantasy": 0.6, "Comedy": 0.4},
}
ALL_GENRES = sorted({g for c in CLUSTERS.values() for g in c})

ADJ = ["Solar", "Velvet", "Copper", "Midnight", "Paper", "Silent", "Hollow", "Crimson",
       "Glass", "Electric", "Wandering", "Lucky", "Frozen", "Golden", "Distant", "Restless",
       "Quiet", "Neon", "Brass", "Clockwork", "Painted", "Salt", "Thunder", "Lantern",
       "Pocket", "Marble", "Rusty", "Orbiting", "Laughing", "Borrowed"]
NOUN = ["Ferry", "Orchard", "Lighthouse", "Parade", "Harbor", "Engine", "Comet", "Garden",
        "Signal", "Carousel", "Archive", "Tide", "Meadow", "Station", "Wager", "Duet",
        "Labyrinth", "Kettle", "Satellite", "Caravan", "Pantry", "Waltz", "Telescope",
        "Bakery", "Monsoon", "Ledger", "Cipher", "Balloon", "Junction", "Quarry"]

# Hand-placed titles with a role in tests or the demo.
SPECIAL_MOVIES = [
    ("Solar Ferry", ("Sci-Fi", "Adventure"), "scifi"),
    ("Café Orbital", ("Sci-Fi", "Comedy"), "scifi"),        # Latin-1 encoded title
    ("Untitled Reel", (), None),                             # no genres -> zero vector
    ("Starlight Encore", ("Sci-Fi", "Comedy"), "scifi"),     # first rated after T0
]
LATE_RELEASE_TITLE = "Starlight Encore"
LATE_RELEASE_FRACTION = 0.80  # of the time period


def _movie_id(k: int) -> int:
    return 3 * k + 1 + (k // 10) * 5   # deliberately non-contiguous


def generate(seed: int = SEED):
    rng = np.random.default_rng(seed)
    names = [f"{a} {n}" for a in ADJ for n in NOUN]
    rng.shuffle(names)
    titles = [t for t, _, _ in SPECIAL_MOVIES]
    for nm in names:
        if len(titles) == N_MOVIES:
            break
        if nm not in titles:
            titles.append(("The " if rng.random() < 0.3 else "") + nm)
    cluster_names = list(CLUSTERS)
    movies = []
    for k, title in enumerate(titles):
        year = int(rng.integers(1955, 2003))
        if k < len(SPECIAL_MOVIES):
            genres = SPECIAL_MOVIES[k][1]
        else:
            c = CLUSTERS[cluster_names[int(rng.integers(len(cluster_names)))]]
            gs = list(c)
            p = np.array([c[g] for g in gs])
            n_g = int(rng.choice([1, 2, 3], p=[0.35, 0.45, 0.20]))
            chosen = set(rng.choice(gs, size=min(n_g, len(gs)), replace=False, p=p / p.sum()))
            if rng.random() < 0.15:  # a genre from outside the cluster: overlapping tastes
                chosen.add(ALL_GENRES[int(rng.integers(len(ALL_GENRES)))])
            genres = tuple(sorted(chosen))
        movies.append({"item_id": _movie_id(k), "title": f"{title} ({year})",
                       "genres": genres, "quality": float(rng.normal(0, 0.5)),
                       "weight": float(np.exp(rng.normal(0, 1.0)))})
    movies[0]["weight"] *= 4.0  # Solar Ferry is a well-known title in this universe
    period = PERIOD_END - PERIOD_START
    late_idx = titles.index(LATE_RELEASE_TITLE)
    late_from = PERIOD_START + int(LATE_RELEASE_FRACTION * period)

    gidx = {g: i for i, g in enumerate(ALL_GENRES)}
    M = np.zeros((len(movies), len(ALL_GENRES)))
    for k, m in enumerate(movies):
        for g in m["genres"]:
            M[k, gidx[g]] = 1.0
    quality = np.array([m["quality"] for m in movies])
    weight = np.array([m["weight"] for m in movies])

    def pref_vector(cluster: str) -> np.ndarray:
        v = np.zeros(len(ALL_GENRES))
        for g, w in CLUSTERS[cluster].items():
            v[gidx[g]] = w
        return v

    rows = []
    for uid in range(1, N_USERS + 1):
        c1 = cluster_names[int(rng.integers(len(cluster_names)))]
        pref = pref_vector(c1)
        if rng.random() < 0.30:  # overlapping tastes
            c2 = cluster_names[int(rng.integers(len(cluster_names)))]
            pref = np.maximum(pref, 0.5 * pref_vector(c2))
        shift_to = None
        if rng.random() < 0.10:  # taste shift part-way through the timeline
            shift_to = pref_vector("comedy" if c1 != "comedy" else "dark")
        critic = uid == 7  # the viewer who never rates anything above 3
        bias = float(rng.normal(0, 0.3))
        n_events = int(np.clip(rng.lognormal(3.3, 0.7), 4, 160))
        if rng.random() < 0.06:
            start = PERIOD_START + int(rng.uniform(0.82, 0.92) * period)  # late joiners
        else:
            start = PERIOD_START + int(rng.beta(1.2, 1.6) * 0.85 * period)
        t = start
        seen: set[int] = set()
        produced = 0
        while produced < n_events and t < PERIOD_END:
            size = int(rng.integers(1, 7))
            bulk = rng.random() < 0.35  # bulk sessions create timestamp ties
            for s in range(size):
                if produced >= n_events:
                    break
                cur = shift_to if (shift_to is not None and produced > 0.6 * n_events) else pref
                aff = (M * cur).max(axis=1)
                avail = np.array([k not in seen and (k != late_idx or t >= late_from)
                                  for k in range(len(movies))])
                if not avail.any():
                    break
                w = weight * np.exp(2.5 * aff) * avail
                k = int(rng.choice(len(movies), p=w / w.sum()))
                seen.add(k)
                z = 1.6 * aff[k] + quality[k] + bias + rng.normal(0, 0.7)
                r = int(np.clip(np.rint(2.4 + 1.3 * z), 1, 5))
                if critic:
                    r = min(r, 3)
                ts = t if bulk else t + int(rng.integers(20, 400)) * s
                rows.append((uid, movies[k]["item_id"], r, int(ts)))
                produced += 1
            t += int(rng.exponential(6 * 86400)) + 3600
    # Exact duplicate rows (the pipeline must remove these deterministically).
    for j in rng.choice(len(rows), size=5, replace=False):
        rows.append(rows[int(j)])
    # File order is deliberately not time order.
    perm = rng.permutation(len(rows))
    rows = [rows[int(j)] for j in perm]
    return movies, rows


def demo_profiles(movies: list[dict]) -> dict:
    def pick(genre: str, n: int, exclude: tuple[int, ...] = ()) -> list[int]:
        cand = [m for m in movies if genre in m["genres"] and m["item_id"] not in exclude
                and not m["title"].startswith(LATE_RELEASE_TITLE)]
        cand.sort(key=lambda m: (-m["weight"], m["item_id"]))
        return [m["item_id"] for m in cand[:n]]

    nova = pick("Sci-Fi", 8)
    comedy = pick("Comedy", 4, exclude=tuple(nova))
    juno = comedy + pick("Romance", 4, exclude=tuple(nova + comedy))
    return {
        "_note": "Fictional demo profiles. Likes are listed oldest -> newest.",
        "profiles": {
            "nova": {"name": "Nova", "blurb": "Long-time science-fiction fan", "likes": nova},
            "juno": {"name": "Juno", "blurb": "Comedy and romance regular", "likes": juno},
            "blank": {"name": "Blank start", "blurb": "No history yet", "likes": []},
        },
    }


def write(out_dir: Path = FIXTURE_DIR / "demo", seed: int = SEED) -> dict:
    movies, rows = generate(seed)
    out_dir.mkdir(parents=True, exist_ok=True)
    movie_lines = [f"{m['item_id']}::{m['title']}::{'|'.join(m['genres'])}" for m in movies]
    (out_dir / "movies.dat").write_bytes(("\n".join(movie_lines) + "\n").encode("latin-1"))
    (out_dir / "ratings.dat").write_text("\n".join(f"{u}::{i}::{r}::{t}"
                                                   for u, i, r, t in rows) + "\n")
    (out_dir / "demo_profiles.json").write_text(json.dumps(demo_profiles(movies), indent=2)
                                                + "\n")
    return {"movies": len(movies), "ratings_rows": len(rows), "dir": str(out_dir)}
