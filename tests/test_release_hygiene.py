"""Release checks: documented links and commands exist; no MovieLens rows or secrets ship."""

from __future__ import annotations

import json
import re

from reelshift.config import REPO_ROOT

SKIP_DIRS = {".venv", "local", "node_modules", "dist", ".git", ".pytest_cache", ".ruff_cache",
             "test-results", "playwright-report", "__pycache__"}


def _files(pattern: str):
    for p in REPO_ROOT.rglob(pattern):
        if not SKIP_DIRS & set(p.relative_to(REPO_ROOT).parts):
            yield p


def _docs():
    return [p for p in _files("*.md") if p.name != "ReelShift_Build_Prompt.md"]


def test_relative_markdown_links_resolve():
    broken = []
    for md in _docs():
        for target in re.findall(r"\[[^\]]*\]\(([^)\s]+)\)", md.read_text()):
            if re.match(r"(https?:|mailto:|#)", target):
                continue
            path = target.split("#")[0]
            path = re.sub(r":\d+$", "", path)
            if path and not (md.parent / path).exists():
                broken.append(f"{md.relative_to(REPO_ROOT)} -> {target}")
    assert not broken, broken


def test_documented_make_targets_exist():
    targets = set(re.findall(r"^([a-z][\w-]*):", (REPO_ROOT / "Makefile").read_text(), re.M))
    missing = set()
    for md in _docs():
        text = md.read_text()
        code = re.findall(r"```[a-z]*\n(.*?)```", text, re.S) + re.findall(r"`([^`\n]+)`", text)
        for chunk in code:
            for t in re.findall(r"\bmake ([a-z][\w-]*)", chunk):
                if t not in targets:
                    missing.add(f"{md.relative_to(REPO_ROOT)}: make {t}")
    assert not missing, sorted(missing)


def test_no_movielens_rows_archives_or_large_files_ship():
    bad = []
    for p in _files("*"):
        if not p.is_file():
            continue
        rel = p.relative_to(REPO_ROOT)
        if p.name in {"ratings.dat", "users.dat", "movies.dat"} and rel.parts[0] != "fixtures":
            bad.append(f"data file {rel}")
        if p.suffix in {".zip", ".npz", ".pt", ".sqlite3"}:
            bad.append(f"artifact {rel}")
        if p.stat().st_size > 2_000_000:
            bad.append(f"large file {rel}")
    assert not bad, bad


def test_reports_are_aggregate_only():
    banned = {"user", "user_id", "records", "ratings", "history", "token"}

    def walk(o, where):
        if isinstance(o, dict):
            assert not banned & set(o), f"{where}: row-level key {banned & set(o)}"
            for v in o.values():
                walk(v, where)
        elif isinstance(o, list):
            assert len(o) <= 500, f"{where}: list of {len(o)} entries looks row-level"
            for v in o:
                walk(v, where)
    for f in (REPO_ROOT / "reports").rglob("*.json"):
        walk(json.loads(f.read_text()), f.name)


def test_no_secrets_in_tracked_text():
    pat = re.compile(r"(BEGIN [A-Z ]*PRIVATE KEY|AKIA[0-9A-Z]{16}|sk-[A-Za-z0-9]{20,}|"
                     r"ghp_[A-Za-z0-9]{30,})")
    hits = []
    for ext in ("*.py", "*.ts", "*.tsx", "*.md", "*.toml", "*.json", "*.yml", "*.sh"):
        for p in _files(ext):
            if p.name in {"package-lock.json"}:
                continue
            if pat.search(p.read_text(errors="ignore")):
                hits.append(str(p.relative_to(REPO_ROOT)))
    assert not hits, hits
