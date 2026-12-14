"""MovieLens 1M adapter (also reads the fixture, which uses the same `::` format).

ratings.dat: userId::movieId::rating::timestamp   (no header)
movies.dat:  movieId::title::Genre1|Genre2         (no header, legacy Latin-1 text)
users.dat is skipped entirely: demographics are out of scope.

The archive is never extracted to disk: members are validated and read in memory,
so an unsafe member path cannot write anywhere.
"""

from __future__ import annotations

import re
import zipfile
from dataclasses import dataclass, field
from pathlib import Path, PurePosixPath

import numpy as np

TITLE_ENCODING = "latin-1"
REQUIRED_MEMBERS = ("ratings.dat", "movies.dat")
MAX_MEMBER_BYTES = 512 * 1024 * 1024  # refuse absurd members (zip bombs)
_YEAR = re.compile(r"\((\d{4})\)\s*$")


class DataError(RuntimeError):
    """Raised for corrupt or unusable input. Never silently recovered."""


@dataclass(frozen=True)
class Movie:
    item_id: int
    title: str
    genres: tuple[str, ...]
    year: int | None  # display only, never a model feature


@dataclass
class Rejection:
    source: str
    line: int
    reason: str
    detail: str = ""

    def as_dict(self) -> dict:
        return {"source": self.source, "line": self.line, "reason": self.reason,
                "detail": self.detail}


@dataclass
class RawData:
    movies: list[Movie]
    user: np.ndarray
    item: np.ndarray
    rating: np.ndarray
    ts: np.ndarray
    line: np.ndarray
    raw_rating_rows: int
    raw_movie_rows: int
    rejections: list[Rejection] = field(default_factory=list)


def parse_movies(text: str, source: str = "movies.dat") -> tuple[list[Movie], list[Rejection]]:
    movies: list[Movie] = []
    rejections: list[Rejection] = []
    for n, line in enumerate(text.splitlines(), start=1):
        if not line.strip():
            continue
        parts = line.split("::")
        if len(parts) < 3:
            rejections.append(Rejection(source, n, "malformed_row", line[:80]))
            continue
        raw_id, genres_raw = parts[0], parts[-1]
        title = "::".join(parts[1:-1]).strip()
        try:
            item_id = int(raw_id)
        except ValueError:
            rejections.append(Rejection(source, n, "malformed_row", "non-integer movieId"))
            continue
        if not title:
            rejections.append(Rejection(source, n, "malformed_row", "empty title"))
            continue
        genres = tuple(g for g in genres_raw.strip().split("|") if g and g != "(no genres listed)")
        m = _YEAR.search(title)
        movies.append(Movie(item_id, title, genres, int(m.group(1)) if m else None))
    return movies, rejections


def parse_ratings(text: str, source: str = "ratings.dat"):
    users, items, ratings, tss, lines = [], [], [], [], []
    rejections: list[Rejection] = []
    raw_rows = 0
    for n, line in enumerate(text.splitlines(), start=1):
        if not line.strip():
            continue
        raw_rows += 1
        parts = line.strip().split("::")
        if len(parts) != 4:
            rejections.append(Rejection(source, n, "malformed_row", f"{len(parts)} fields"))
            continue
        try:
            u, i, t = int(parts[0]), int(parts[1]), int(parts[3])
            r = float(parts[2])
        except ValueError:
            rejections.append(Rejection(source, n, "malformed_row", "non-numeric field"))
            continue
        if not np.isfinite(r):
            rejections.append(Rejection(source, n, "malformed_row", "non-finite rating"))
            continue
        users.append(u)
        items.append(i)
        ratings.append(r)
        tss.append(t)
        lines.append(n)
    return (
        np.asarray(users, dtype=np.int64),
        np.asarray(items, dtype=np.int64),
        np.asarray(ratings, dtype=np.float64),
        np.asarray(tss, dtype=np.int64),
        np.asarray(lines, dtype=np.int64),
        raw_rows,
        rejections,
    )


def _to_raw(movies_text: str, ratings_text: str) -> RawData:
    movies, movie_rej = parse_movies(movies_text)
    u, i, r, t, ln, raw_rows, rating_rej = parse_ratings(ratings_text)
    raw_movie_rows = sum(1 for line in movies_text.splitlines() if line.strip())
    return RawData(movies, u, i, r, t, ln, raw_rows, raw_movie_rows, movie_rej + rating_rej)


def read_dat_dir(path: Path) -> RawData:
    """Read an unpacked directory with ratings.dat and movies.dat (fixture mode)."""
    missing = [m for m in REQUIRED_MEMBERS if not (path / m).is_file()]
    if missing:
        raise DataError(f"{path}: missing required file(s): {', '.join(missing)}")
    movies_text = (path / "movies.dat").read_bytes().decode(TITLE_ENCODING)
    ratings_text = (path / "ratings.dat").read_bytes().decode(TITLE_ENCODING)
    return _to_raw(movies_text, ratings_text)


def safe_member(name: str) -> bool:
    p = PurePosixPath(name)
    return not (
        name.startswith(("/", "\\"))
        or "\\" in name
        or ".." in p.parts
        or (len(name) > 1 and name[1] == ":")
    )


def read_ml1m_archive(path: Path) -> RawData:
    """Validate and read the official ml-1m.zip without extracting it."""
    if not path.is_file():
        raise DataError(f"archive not found: {path}")
    try:
        zf = zipfile.ZipFile(path)
    except zipfile.BadZipFile as e:
        raise DataError(f"{path}: not a valid zip archive ({e})") from e
    with zf:
        names = zf.namelist()
        unsafe = [n for n in names if not safe_member(n)]
        if unsafe:
            raise DataError(f"{path}: unsafe member path(s) rejected: {unsafe[:3]}")
        bad = zf.testzip()
        if bad is not None:
            raise DataError(f"{path}: corrupt member {bad} (CRC mismatch)")
        members = {}
        for req in REQUIRED_MEMBERS:
            matches = [n for n in names if PurePosixPath(n).name == req]
            if len(matches) != 1:
                raise DataError(f"{path}: expected exactly one {req}, found {len(matches)}")
            info = zf.getinfo(matches[0])
            if info.file_size > MAX_MEMBER_BYTES:
                raise DataError(f"{path}: {req} is implausibly large ({info.file_size} bytes)")
            members[req] = zf.read(matches[0]).decode(TITLE_ENCODING)
    return _to_raw(members["movies.dat"], members["ratings.dat"])
