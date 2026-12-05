"""Who cites a paper and what it cites, through the public Semantic Scholar graph.

The agent found its papers on arXiv; this follows the citation graph one step out so it can see what a
paper builds on and what came after. Read-only, polite (one request per 3 s) and cached for 24 h. The
public endpoint needs no key; RC_S2_KEY raises the rate limit and RC_S2_URL overrides the endpoint.
"""
from __future__ import annotations

import json
import os
import threading
import time

from . import arxiv, cache
from .text import clip

MIN_GAP = 3.0
CACHE_TTL = 24 * 3600
FIELDS = "title,year,venue,authors,externalIds,citationCount"
_lock = threading.Lock()
_last = 0.0


class ScholarError(RuntimeError):
    pass


def _base() -> str:
    return os.environ.get("RC_S2_URL", "https://api.semanticscholar.org/graph/v1").rstrip("/")


def _wait() -> None:
    global _last
    with _lock:
        gap = MIN_GAP - (time.time() - _last)
        if gap > 0:
            time.sleep(gap)
        _last = time.time()


def _get_json(url: str) -> dict:
    import urllib.error
    import urllib.request

    """One polite JSON GET, retried once on 429/5xx. Tests patch this."""
    headers = {"User-Agent": "arxie/0.1 (open-source; local use)"}
    if os.environ.get("RC_S2_KEY"):
        headers["x-api-key"] = os.environ["RC_S2_KEY"]
    last: Exception | None = None
    for _ in range(2):
        _wait()
        try:
            req = urllib.request.Request(url, headers=headers)
            with urllib.request.urlopen(req, timeout=20) as r:
                return json.load(r)
        except urllib.error.HTTPError as e:
            last = e
            if e.code not in (429, 500, 502, 503):
                break
        except (urllib.error.URLError, TimeoutError, OSError) as e:
            last = e
    detail = " ".join(str(last or "").split())[:120]
    raise ScholarError(f"Semantic Scholar is unavailable ({detail}); continue without the graph")


def graph(paper_id: str, kind: str = "citations", limit: int = 10) -> list[dict]:
    """Papers that cite `paper_id` (kind="citations") or that it references (kind="references").

    Returns [{id (arXiv, may be ""), paper_id (S2), title, year, venue, authors[:3], citations, url}],
    most cited first. Read-only, cached 24 h.
    """
    import urllib.parse

    if kind not in ("citations", "references"):
        raise ScholarError(f"unknown citation kind {kind!r}")
    pid = (paper_id or "").strip().rstrip("/")
    if not arxiv.is_id(pid):
        raise ScholarError(f"not an arXiv id: {paper_id!r}")
    limit = min(20, max(5, limit))
    key = f"s2:{kind}:{pid}:{limit}"
    hit = cache.get(key, CACHE_TTL)
    if hit is not None:
        return hit
    q = urllib.parse.urlencode({"fields": FIELDS, "limit": limit})
    data = _get_json(f"{_base()}/paper/arXiv:{urllib.parse.quote(pid)}/{kind}?{q}")
    out = []
    for row in data.get("data") or []:
        p = row.get("citingPaper" if kind == "citations" else "citedPaper") or {}
        title = clip(str(p.get("title") or ""), 180)
        if not title:
            continue
        ext = p.get("externalIds") or {}
        aid = str(ext.get("ArXiv") or "")
        sid = str(p.get("paperId") or "")
        authors = [str(a.get("name") or "").strip() for a in (p.get("authors") or [])]
        out.append({
            "id": aid,
            "paper_id": sid,
            "title": title,
            "year": p.get("year"),
            "venue": clip(str(p.get("venue") or ""), 60),
            "authors": [a for a in authors if a][:3],
            "citations": int(p.get("citationCount") or 0),
            "url": f"https://arxiv.org/abs/{aid}" if aid else f"https://www.semanticscholar.org/paper/{sid}",
        })
    out.sort(key=lambda x: (-x["citations"], x["title"]))
    cache.put(key, out, CACHE_TTL)
    return out
