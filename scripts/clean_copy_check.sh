#!/usr/bin/env bash
# Verify the release from a clean copy: only the files a fresh checkout would contain (the
# .gitignore rules drop local/, .venv, node_modules, build output), then run the fixture
# quickstart end to end. Needs the uv and npm caches or network for `make setup` and
# `make web-setup`; it never downloads MovieLens.
set -euo pipefail
SRC="$(cd "$(dirname "$0")/.." && pwd)"
BASE="${CLEAN_COPY_DIR:-$(mktemp -d)}"
DEST="$BASE/ReelShift"
rm -rf "$DEST"
mkdir -p "$DEST"
rsync -a --exclude-from="$SRC/.gitignore" --exclude=.claude/settings.local.json \
  --exclude=tsconfig.tsbuildinfo "$SRC/" "$DEST/"
cd "$DEST"
echo "[clean-copy] $DEST ($(find . -type f | wc -l | tr -d ' ') files, $(du -sh . | cut -f1))"

fail() { echo "[clean-copy] FAIL: $*"; exit 1; }
[ ! -e local ] || fail "local/ was copied"
leaks=$(find . \( -name 'ratings.dat' -o -name 'users.dat' -o -name 'movies.dat' \) \
  -not -path './fixtures/*' -print)
[ -z "$leaks" ] || fail "MovieLens-format data outside fixtures/: $leaks"
big=$(find . -type f -size +2M -print)
[ -z "$big" ] || fail "unexpectedly large files: $big"

export UV_LINK_MODE=copy
make setup
make check
make demo
make web-setup
make e2e
make report DATA=fixture
echo "[clean-copy] PASS: setup, check, demo, e2e and report ran from a clean copy at $DEST"
