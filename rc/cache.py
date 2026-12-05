"""Tiny SQLite key/value cache. Makes repeat searches instant and keeps us polite to arXiv."""
from __future__ import annotations

import json
import os
import time

_DEFAULT = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), ".cache", "rc.sqlite")


def _conn() -> sqlite3.Connection:
    import sqlite3

    path = os.environ.get("RC_CACHE", _DEFAULT)
    os.makedirs(os.path.dirname(path), exist_ok=True)
    c = sqlite3.connect(path, timeout=10)
    c.execute("CREATE TABLE IF NOT EXISTS kv (k TEXT PRIMARY KEY, v TEXT NOT NULL, ts REAL NOT NULL)")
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
        finally:
            c.close()
    except Exception:  # noqa: BLE001 - cache is best-effort, a bad path must not crash a run
        pass
