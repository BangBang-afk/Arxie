"""Tiny SQLite key/value cache. Makes repeat searches instant and keeps us polite to arXiv."""
from __future__ import annotations

import json
import os
import time

_DEFAULT = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), ".cache", "rc.sqlite")

MAX_AGE = 14 * 24 * 3600.0  # seconds; entries without a TTL are dropped after this
MAX_ROWS = 2000  # keeps the file small even with many distinct queries


def _conn() -> sqlite3.Connection:
    import sqlite3

    path = os.environ.get("RC_CACHE", _DEFAULT)
    os.makedirs(os.path.dirname(path), exist_ok=True)
    c = sqlite3.connect(path, timeout=10)
    c.execute(
        "CREATE TABLE IF NOT EXISTS kv (k TEXT PRIMARY KEY, v TEXT NOT NULL, ts REAL NOT NULL, exp REAL)"
    )
    cols = {row[1] for row in c.execute("PRAGMA table_info(kv)")}
    if "exp" not in cols:  # an older cache file: upgrade it in place
        c.execute("ALTER TABLE kv ADD COLUMN exp REAL")
    c.execute("CREATE INDEX IF NOT EXISTS kv_ts ON kv (ts)")
    return c


def get(key: str, ttl: float | None = None):
    """Return the cached value, or None on a miss, an expired entry or a broken cache."""
    try:
        c = _conn()
        try:
            row = c.execute("SELECT v, ts, exp FROM kv WHERE k = ?", (key,)).fetchone()
        finally:
            c.close()
    except Exception:  # noqa: BLE001 - a broken cache path must never fail a search
        return None
    if not row:
        return None
    value, ts, exp = row
    now = time.time()
    if exp is not None and now > exp:
        return None
    if ttl is not None and exp is None and now - ts > ttl:
        return None
    try:
        return json.loads(value)
    except ValueError:
        return None  # a corrupt row is a miss, not a crash


def put(key: str, value, ttl: float | None = None) -> None:
    """Store a value with an expiry when a ttl is given (and prune while we are here)."""
    try:
        c = _conn()
        try:
            now = time.time()
            with c:
                c.execute(
                    "INSERT OR REPLACE INTO kv (k, v, ts, exp) VALUES (?, ?, ?, ?)",
                    (key, json.dumps(value), now, now + ttl if ttl else None),
                )
                _prune(c)
        finally:
            c.close()
    except Exception:  # noqa: BLE001 - cache is best-effort, a bad path must not crash a run
        pass


def _prune(c) -> None:
    """Drop expired entries and the oldest overflow so the file cannot grow forever."""
    now = time.time()
    c.execute(
        "DELETE FROM kv WHERE (exp IS NOT NULL AND exp < ?) OR (exp IS NULL AND ts < ?)",
        (now, now - MAX_AGE),
    )
    c.execute(
        "DELETE FROM kv WHERE rowid NOT IN "
        "(SELECT rowid FROM kv ORDER BY ts DESC, rowid DESC LIMIT ?)",
        (MAX_ROWS,),
    )


def stats() -> dict:
    """Row count and file size, for /api/status. Never raises."""
    try:
        c = _conn()
        try:
            rows = c.execute("SELECT COUNT(*) FROM kv").fetchone()[0]
            size = os.path.getsize(os.environ.get("RC_CACHE", _DEFAULT))
        finally:
            c.close()
    except Exception:  # noqa: BLE001
        return {"rows": 0, "bytes": 0}
    return {"rows": int(rows), "bytes": int(size)}


def clear() -> int:
    """Delete every cached entry. Returns how many rows went away (0 on a broken cache)."""
    try:
        c = _conn()
        try:
            with c:
                n = c.execute("SELECT COUNT(*) FROM kv").fetchone()[0]
                c.execute("DELETE FROM kv")
        finally:
            c.close()
    except Exception:  # noqa: BLE001
        return 0
    return int(n)
