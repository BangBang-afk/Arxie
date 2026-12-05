"""Tiny SQLite key/value cache. Makes repeat searches instant and keeps us polite to arXiv."""
from __future__ import annotations

import json
import os
import time

_DEFAULT = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), ".cache", "rc.sqlite")

MAX_AGE = 14 * 24 * 3600.0  # seconds; older entries are never useful again
MAX_ROWS = 2000  # keeps the file small even with many distinct queries


def _conn() -> sqlite3.Connection:
    import sqlite3

    path = os.environ.get("RC_CACHE", _DEFAULT)
    os.makedirs(os.path.dirname(path), exist_ok=True)
    c = sqlite3.connect(path, timeout=10)
    c.execute("CREATE TABLE IF NOT EXISTS kv (k TEXT PRIMARY KEY, v TEXT NOT NULL, ts REAL NOT NULL)")
    c.execute("CREATE INDEX IF NOT EXISTS kv_ts ON kv (ts)")
    return c


def get(key: str, ttl: float | None = None):
    try:
        c = _conn()
        try:
            row = c.execute("SELECT v, ts FROM kv WHERE k = ?", (key,)).fetchone()
        finally:
            c.close()
    except Exception:  # noqa: BLE001 - a broken cache path must never fail a search
        return None
    if not row:
        return None
    if ttl is not None and time.time() - row[1] > ttl:
        return None
    return json.loads(row[0])


def put(key: str, value) -> None:
    try:
        c = _conn()
        try:
            with c:
                c.execute(
                    "INSERT OR REPLACE INTO kv (k, v, ts) VALUES (?, ?, ?)",
                    (key, json.dumps(value), time.time()),
                )
                _prune(c)
        finally:
            c.close()
    except Exception:  # noqa: BLE001 - cache is best-effort, a bad path must not crash a run
        pass


def _prune(c) -> None:
    """Drop expired entries and the oldest overflow so the file cannot grow forever."""
    c.execute("DELETE FROM kv WHERE ts < ?", (time.time() - MAX_AGE,))
    c.execute(
        "DELETE FROM kv WHERE rowid NOT IN "
        "(SELECT rowid FROM kv ORDER BY ts DESC, rowid DESC LIMIT ?)",
        (MAX_ROWS,),
    )
