"""Demo-session state in SQLite: idempotent feedback, undo, versions, expiry, isolation.

- A session is created only from a fictional profile or a blank start. The browser holds an
  opaque random token; the database stores only its SHA-256, so a leaked database holds no
  usable token.
- Every write runs in one `BEGIN IMMEDIATE` transaction. `(session, event_id)` is the primary
  key, so a retried event cannot apply twice: the same ID with the same body replays the
  stored result, and the same ID with a different body is a conflict.
- Writes carry the state version the client last saw. A mismatch is reported as stale (409)
  instead of silently applying feedback to a feed the viewer never saw.
- Undo reverses the most recent applied event only, and undoing it again is a no-op.
"""

from __future__ import annotations

import hashlib
import json
import secrets
import sqlite3
import threading
import time
from dataclasses import dataclass, field
from pathlib import Path

SCHEMA = """
CREATE TABLE IF NOT EXISTS sessions (
    sid_hash TEXT PRIMARY KEY,
    profile  TEXT NOT NULL,
    created  REAL NOT NULL,
    expires  REAL NOT NULL,
    version  INTEGER NOT NULL DEFAULT 0
);
CREATE TABLE IF NOT EXISTS events (
    sid_hash   TEXT NOT NULL REFERENCES sessions(sid_hash) ON DELETE CASCADE,
    event_id   TEXT NOT NULL,
    seq        INTEGER NOT NULL,
    kind       TEXT NOT NULL CHECK (kind IN ('like', 'hide')),
    item_id    INTEGER NOT NULL,
    request_id TEXT,
    body_hash  TEXT NOT NULL,
    undone     INTEGER NOT NULL DEFAULT 0,
    PRIMARY KEY (sid_hash, event_id),
    UNIQUE (sid_hash, seq)
);
"""


class StateError(Exception):
    """A client error with an HTTP status and a message safe to show."""

    def __init__(self, status: int, code: str, message: str):
        super().__init__(message)
        self.status, self.code, self.message = status, code, message


@dataclass
class SessionState:
    profile: str
    version: int
    liked: list[int] = field(default_factory=list)       # external IDs, oldest -> newest
    hidden: list[int] = field(default_factory=list)
    last_event: dict | None = None                       # most recent applied event


def _hash(token: str) -> str:
    return hashlib.sha256(token.encode()).hexdigest()


def body_hash(kind: str, item_id: int, request_id: str | None) -> str:
    return hashlib.sha256(json.dumps([kind, item_id, request_id]).encode()).hexdigest()


class StateStore:
    def __init__(self, path: Path | str, ttl_seconds: float, profiles: dict[str, list[int]],
                 clock=time.time):
        self.ttl, self.profiles, self.clock = ttl_seconds, profiles, clock
        if str(path) != ":memory:":
            Path(path).parent.mkdir(parents=True, exist_ok=True)
        self.db = sqlite3.connect(str(path), check_same_thread=False, isolation_level=None)
        self.db.execute("PRAGMA foreign_keys = ON")
        self.db.executescript(SCHEMA)
        self.lock = threading.Lock()

    # ------------------------------------------------------------------ helpers
    def _tx(self):
        store = self

        class Tx:
            def __enter__(self_inner):
                store.lock.acquire()
                store.db.execute("BEGIN IMMEDIATE")
                return store.db

            def __exit__(self_inner, exc_type, exc, tb):
                try:
                    store.db.execute("ROLLBACK" if exc_type else "COMMIT")
                finally:
                    store.lock.release()
                return False
        return Tx()

    def _row(self, db, token: str | None):
        if not token:
            raise StateError(401, "no_session", "No demo session. Start one first.")
        row = db.execute("SELECT sid_hash, profile, expires, version FROM sessions "
                         "WHERE sid_hash = ?", (_hash(token),)).fetchone()
        if row is None:
            raise StateError(401, "unknown_session", "This demo session no longer exists. "
                             "Start a new one.")
        if row[2] < self.clock():
            db.execute("DELETE FROM sessions WHERE sid_hash = ?", (row[0],))
            raise StateError(401, "session_expired", "This demo session expired. "
                             "Start a new one.")
        db.execute("UPDATE sessions SET expires = ? WHERE sid_hash = ?",
                   (self.clock() + self.ttl, row[0]))
        return row

    def _state(self, db, sid: str, profile: str, version: int) -> SessionState:
        st = SessionState(profile, version, liked=list(self.profiles[profile]))
        rows = db.execute("SELECT event_id, seq, kind, item_id FROM events WHERE sid_hash = ? "
                          "AND undone = 0 ORDER BY seq", (sid,)).fetchall()
        for event_id, seq, kind, item in rows:
            (st.liked if kind == "like" else st.hidden).append(item)
            st.last_event = {"event_id": event_id, "seq": seq, "action": kind, "item_id": item}
        return st

    # ------------------------------------------------------------------ API
    def create(self, profile: str) -> tuple[str, SessionState]:
        if profile not in self.profiles:
            raise StateError(422, "unknown_profile", f"Unknown profile {profile!r}. "
                             f"Choose one of: {', '.join(self.profiles)}.")
        token = secrets.token_urlsafe(32)
        now = self.clock()
        with self._tx() as db:
            db.execute("DELETE FROM sessions WHERE expires < ?", (now,))
            db.execute("INSERT INTO sessions VALUES (?, ?, ?, ?, 0)",
                       (_hash(token), profile, now, now + self.ttl))
            return token, self._state(db, _hash(token), profile, 0)

    def get(self, token: str | None) -> SessionState:
        with self._tx() as db:
            sid, profile, _, version = self._row(db, token)
            return self._state(db, sid, profile, version)

    def delete(self, token: str | None) -> None:
        with self._tx() as db:
            sid = self._row(db, token)[0]
            db.execute("DELETE FROM sessions WHERE sid_hash = ?", (sid,))

    def feedback(self, token: str | None, event_id: str, kind: str, item_id: int,
                 request_id: str | None, expected_version: int, valid_item) -> tuple[
                     SessionState, bool]:
        """Apply once. Returns (state, applied). `valid_item(id)` checks the catalog."""
        bh = body_hash(kind, item_id, request_id)
        with self._tx() as db:
            sid, profile, _, version = self._row(db, token)
            prior = db.execute("SELECT body_hash FROM events WHERE sid_hash = ? AND "
                               "event_id = ?", (sid, event_id)).fetchone()
            if prior is not None:
                if prior[0] != bh:
                    raise StateError(409, "event_conflict", "This event ID was already used "
                                     "with a different item or action.")
                return self._state(db, sid, profile, version), False      # retry: no-op
            if expected_version != version:
                raise StateError(409, "stale_state", f"The feed changed (state version "
                                 f"{version}, you sent {expected_version}). Refresh first.")
            if not valid_item(item_id):
                raise StateError(422, "unknown_item", f"Item {item_id} is not in this "
                                 "model's catalog.")
            st = self._state(db, sid, profile, version)
            if item_id in st.liked or item_id in st.hidden:
                raise StateError(409, "already_acted", "You already liked or hid this title.")
            seq = (db.execute("SELECT COALESCE(MAX(seq), 0) FROM events WHERE sid_hash = ?",
                              (sid,)).fetchone()[0]) + 1
            db.execute("INSERT INTO events (sid_hash, event_id, seq, kind, item_id, request_id,"
                       " body_hash) VALUES (?, ?, ?, ?, ?, ?, ?)",
                       (sid, event_id, seq, kind, item_id, request_id, bh))
            db.execute("UPDATE sessions SET version = version + 1 WHERE sid_hash = ?", (sid,))
            return self._state(db, sid, profile, version + 1), True

    def undo(self, token: str | None, event_id: str,
             expected_version: int) -> tuple[SessionState, bool]:
        with self._tx() as db:
            sid, profile, _, version = self._row(db, token)
            row = db.execute("SELECT seq, undone FROM events WHERE sid_hash = ? AND "
                             "event_id = ?", (sid, event_id)).fetchone()
            if row is None:
                raise StateError(404, "unknown_event", "No such event in this session.")
            if row[1]:
                return self._state(db, sid, profile, version), False      # already undone
            latest = db.execute("SELECT MAX(seq) FROM events WHERE sid_hash = ? AND "
                                "undone = 0", (sid,)).fetchone()[0]
            if row[0] != latest:
                raise StateError(409, "not_latest", "Only the most recent action can be "
                                 "undone.")
            if expected_version != version:
                raise StateError(409, "stale_state", f"The feed changed (state version "
                                 f"{version}, you sent {expected_version}). Refresh first.")
            db.execute("UPDATE events SET undone = 1 WHERE sid_hash = ? AND event_id = ?",
                       (sid, event_id))
            db.execute("UPDATE sessions SET version = version + 1 WHERE sid_hash = ?", (sid,))
            return self._state(db, sid, profile, version + 1), True
