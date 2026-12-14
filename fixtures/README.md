# Fixtures

Everything in this folder is **original and fictional**: titles, viewers and ratings were
invented for ReelShift. No MovieLens rows are stored here. Fixture metrics are a pipeline check,
never a research result.

| Folder | What it is | Used by |
| --- | --- | --- |
| `demo/` | Larger generated fixture (240 movies, 1,200 viewers) in the MovieLens 1M `::` format. Regenerate with `make fixture`; a test checks it is byte-identical to a fresh generation. `movies.dat` is Latin-1 encoded on purpose. | `make prepare DATA=fixture`, `make baselines DATA=fixture`, `make demo` |
| `demo/demo_profiles.json` | Fictional demo viewers (Nova, Juno, Blank start) as liked-movie lists. | `make demo` |
| `tiny/` | Five movies, four viewers. Hand-worked item-CF, content and popularity values live in `tests/test_baselines.py`. | Exact unit tests |
| `invalid/bad_rows/` | Malformed rows, out-of-range and half-step ratings, an unknown movie, an exact duplicate, a conflicting rating at one timestamp, a negative timestamp and a bad movie row. | Validation tests |
| `invalid/missing_movies/` | A dataset with no `movies.dat`. | Validation tests |

Edge cases built into `demo/`: behaviour clusters, overlapping tastes, taste shifts, multi-genre
movies, a movie with no genres (`Untitled Reel`), a Latin-1 title (`Café Orbital`), late joiners with
no history, a viewer who never rates above 3, five exact duplicate rows, tied timestamps from bulk
rating sessions, and `Starlight Encore`, which is first rated after the training cutoff.
