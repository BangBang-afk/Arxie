"""Check numbers written by a model against the source abstracts.

The model is told to use only the abstract, but small models still invent results. We cannot rewrite the
text without making it wrong, so we flag every significant number that does not occur in the source.
Percentages, decimals and integers >= 10 are checked; small integers are usually sentence numbering or
part of a name ("GPT-4", "top-5") and are skipped to avoid noise.
"""
from __future__ import annotations

import re

_TOKEN = re.compile(r"(?<![\w.])(\d[\d,]*(?:\.\d+)?)(?:\s?%|\s?[×x](?![a-z])|\s?-bit\b)?")


def _core(token: str) -> str:
    m = re.match(r"\d[\d,]*(?:\.\d+)?", token)
    return m.group(0).replace(",", "") if m else ""


def _numbers(text: str) -> list[str]:
    return [_core(t.group(0)) for t in _TOKEN.finditer(text or "") if _core(t.group(0))]


def _interesting(core: str, token: str) -> bool:
    if "%" in token or "." in core:
        return True
    return core.isdigit() and int(core) >= 10


def unsupported(text: str, source: str) -> list[str]:
    """Return the significant numbers in `text` that do not appear in `source` (order kept, deduped)."""
    allowed = set(_numbers(source))
    bad, seen = [], set()
    for m in _TOKEN.finditer(text or ""):
        token = m.group(0).strip()
        core = _core(token)
        if not core or not _interesting(core, token):
            continue
        if core in allowed or core in seen:
            continue
        seen.add(core)
        bad.append(token)
    return bad
