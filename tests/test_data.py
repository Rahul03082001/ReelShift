"""Data contract: encoding, IDs, validation, archives, fixture determinism."""

from __future__ import annotations

import zipfile

import numpy as np
import pytest

from reelshift.config import FIXTURE_DIR
from reelshift.data import fixture
from reelshift.data.catalog import build_catalog
from reelshift.data.movielens import DataError, read_dat_dir, read_ml1m_archive
from reelshift.data.validate import validate

ML1M_MOVIES = "1::Solar Ferry (1986)::Sci-Fi\n2::Café Orbital (1990)::Sci-Fi|Comedy\n"
ML1M_RATINGS = "5::2::4::300\n5::1::5::100\n9::1::3::200\n"


def _zip(path, members: dict[str, bytes]):
    with zipfile.ZipFile(path, "w") as zf:
        for name, data in members.items():
            zf.writestr(name, data)
    return path


def test_latin1_titles_and_noncontiguous_ids(cfg):
    clean = validate(read_dat_dir(FIXTURE_DIR / "demo"), cfg.allowed_ratings)
    titles = {m.title for m in clean.movies.values()}
    assert "Café Orbital (1990)" in titles
    ids = sorted(clean.movies)
    assert ids != list(range(ids[0], ids[0] + len(ids)))  # deliberately non-contiguous


def test_events_sorted_by_time_not_file_order(cfg):
    raw = read_dat_dir(FIXTURE_DIR / "demo")
    assert not np.all(np.diff(raw.ts) >= 0)  # file order is shuffled
    clean = validate(raw, cfg.allowed_ratings)
    assert np.all(np.diff(clean.ts) >= 0)


def test_invalid_rows_are_rejected_with_reasons(cfg):
    clean = validate(read_dat_dir(FIXTURE_DIR / "invalid" / "bad_rows"), cfg.allowed_ratings)
    counts = clean.rejection_counts()
    assert counts == {
        "conflicting_rating_same_timestamp": 2,
        "invalid_timestamp": 1,
        "malformed_row": 3,           # bad movie id, 3-field rating row, non-numeric user
        "rating_invalid_step": 1,     # 3.5 on a whole-star scale
        "rating_out_of_range": 2,     # 6 and 0
        "unknown_item": 1,            # movie 99
    }
    assert clean.duplicates_removed == 1
    kept = sorted(zip(clean.user.tolist(), clean.item.tolist(), strict=True))
    assert kept == [(1, 1), (1, 2), (3, 2)]


def test_missing_movies_file_is_an_error():
    with pytest.raises(DataError, match="movies.dat"):
        read_dat_dir(FIXTURE_DIR / "invalid" / "missing_movies")


def test_ml1m_archive_reads_in_memory_and_skips_users(tmp_path, cfg):
    path = _zip(tmp_path / "ml-1m.zip", {
        "ml-1m/movies.dat": ML1M_MOVIES.encode("latin-1"),
        "ml-1m/ratings.dat": ML1M_RATINGS.encode(),
        "ml-1m/users.dat": b"this is not parsed::at all",
    })
    clean = validate(read_ml1m_archive(path), cfg.allowed_ratings)
    assert clean.n_events == 3
    assert clean.ts.tolist() == [100, 200, 300]
    assert clean.movies[2].title == "Café Orbital (1990)"
    assert not (tmp_path / "ml-1m").exists()  # nothing extracted


@pytest.mark.parametrize("members,match", [
    ({"../evil/ratings.dat": b"1::1::5::1", "ml-1m/movies.dat": b"1::A (1990)::Drama"},
     "unsafe"),
    ({"/abs/ratings.dat": b"1::1::5::1", "ml-1m/movies.dat": b"1::A (1990)::Drama"}, "unsafe"),
    ({"ml-1m/movies.dat": b"1::A (1990)::Drama"}, "ratings.dat"),
])
def test_bad_archives_are_rejected(tmp_path, members, match):
    with pytest.raises(DataError, match=match):
        read_ml1m_archive(_zip(tmp_path / "x.zip", members))


def test_corrupt_archive_is_rejected(tmp_path):
    p = tmp_path / "ml-1m.zip"
    p.write_bytes(b"PK\x03\x04 definitely not a zip")
    with pytest.raises(DataError, match="not a valid zip"):
        read_ml1m_archive(p)


def test_fixture_regenerates_byte_identical(tmp_path):
    fixture.write(tmp_path)
    for name in ("movies.dat", "ratings.dat", "demo_profiles.json"):
        assert (tmp_path / name).read_bytes() == (FIXTURE_DIR / "demo" / name).read_bytes(), name


def test_fixture_edge_cases_present(demo, cfg):
    p = demo
    titles = {m.title.rsplit(" (", 1)[0]: m for m in p.movies.values()}
    cat = build_catalog(p.movies, p.user, p.item, p.rating, p.ts, p.cutoffs[0],
                        cfg.positive_threshold)
    late = titles[fixture.LATE_RELEASE_TITLE].item_id
    assert cat.idx(late) is None, "late release must not be in the frozen catalog"
    assert (p.item == late).any(), "late release must still be rated after the cutoff"
    untitled = cat.idx(titles["Untitled Reel"].item_id)
    assert untitled is not None and cat.genres[untitled].sum() == 0
    critic = p.rating[p.user == 7]
    assert critic.size > 0 and critic.max() <= 3
    assert p.profile["exact_duplicates_removed"] == 5
    assert p.profile["timestamp_ties"]["groups_with_ties"] > 0
    assert p.manifest["windows"]["C"]["users"] > 0


def test_publisher_md5_is_verified_when_present(tmp_path, cfg):
    import hashlib

    from reelshift.data.prepare import prepare

    movies = "".join(f"{i}::Title {i} (1990)::Drama|Comedy\n" for i in range(1, 6))
    ratings = "".join(f"{u}::{i}::{(u + i) % 5 + 1}::{100 * u + i}\n"
                      for u in range(1, 21) for i in range(1, 6))
    path = _zip(tmp_path / "ml-1m.zip", {"ml-1m/movies.dat": movies.encode(),
                                         "ml-1m/ratings.dat": ratings.encode()})
    md5 = tmp_path / "ml-1m.zip.md5"
    md5.write_text(hashlib.md5(path.read_bytes()).hexdigest() + "  ml-1m.zip\n")
    p = prepare("ml-1m", cfg, path, write=False)
    assert p.ingestion["source"]["publisher_checksum"]["verified"] is True
    assert p.profile["retained_events"] == 100
    md5.write_text("0" * 32 + "\n")
    with pytest.raises(DataError, match="MD5 mismatch"):
        prepare("ml-1m", cfg, path, write=False)


def test_md5_file_formats():
    from reelshift.data.prepare import parse_md5_file

    digest = "c4d9eecfca2ab87c1945afe126590906"
    assert parse_md5_file(f"MD5 (ml-1m.zip) = {digest}\n") == digest  # BSD (GroupLens)
    assert parse_md5_file(f"{digest.upper()}  ml-1m.zip\n") == digest  # GNU
    with pytest.raises(DataError):
        parse_md5_file("MD5 (ml-1m.zip) = not-a-digest")
