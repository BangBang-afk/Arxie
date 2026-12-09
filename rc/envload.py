"""Read a local `.env` file (KEY=VALUE per line) without overriding real environment variables.

Every entry point loads it: `server.py`, `python -m rc` and `python -m rc.mcp`. Set `RC_ENV_FILE`
to read a different file; a missing file is not an error. Tests point it at a name that does not
exist so a developer's own `.env` (a model URL, say) never changes a test result.
"""
from __future__ import annotations

import os

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))


def default_path() -> str:
    return os.environ.get("RC_ENV_FILE") or os.path.join(ROOT, ".env")


def parse(text: str) -> dict[str, str]:
    """KEY=VALUE lines; blank lines and # comments are skipped, surrounding quotes removed."""
    out: dict[str, str] = {}
    for line in text.splitlines():
        line = line.strip()
        if not line or line.startswith("#") or "=" not in line:
            continue
        key, value = line.split("=", 1)
        key = key.strip()
        if key:
            out[key] = value.strip().strip("\"'")
    return out


def load(path: str | None = None) -> int:
    """Fill variables that are not already set. Returns how many were set (0 if unreadable)."""
    try:
        with open(path or default_path(), encoding="utf-8") as f:
            values = parse(f.read())
    except OSError:
        return 0
    added = 0
    for key, value in values.items():
        if key not in os.environ:
            os.environ[key] = value
            added += 1
    return added
