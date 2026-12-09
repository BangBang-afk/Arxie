"""arXiv client: query building, Atom parsing, polite rate limiting, disk cache, offline demo mode."""
from __future__ import annotations

import os
import re
import threading
import time

from . import cache
from .text import STOP

DEFAULT_API = "https://export.arxiv.org/api/query"
NS = {"a": "http://www.w3.org/2005/Atom", "x": "http://arxiv.org/schemas/atom"}


def _api() -> str:
    """Read the endpoint per call, so RC_ARXIV_URL from a .env (or a test) works after import."""
    return os.environ.get("RC_ARXIV_URL", DEFAULT_API)
CACHE_TTL = 24 * 3600
MIN_GAP = 3.0  # arXiv asks for at most one request every 3 seconds
FIXTURE = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "fixtures", "demo_atom.xml")

_lock = threading.Lock()
_last_call = 0.0

ARXIV_ID = re.compile(r"\d{4}\.\d{4,5}|[a-z][a-z-]*(?:\.[A-Z]{2})?/\d{7}")


class ArxivError(RuntimeError):
    pass


def is_id(pid: str) -> bool:
    """True for a new-style (2401.12345) or old-style (cs/9901001) arXiv id."""
    return bool(ARXIV_ID.fullmatch((pid or "").strip().rstrip("/")))


def _clean(s: str | None) -> str:
    return " ".join((s or "").split())


def parse(xml_text: str) -> list[dict]:
    """Parse an arXiv Atom feed into plain dicts."""
    import xml.etree.ElementTree as ET

    try:
        root = ET.fromstring(xml_text)
    except ET.ParseError as e:
        raise ArxivError(f"Could not parse arXiv response: {e}") from e
    papers = []
    for e in root.findall("a:entry", NS):
        raw_id = _clean(e.findtext("a:id", "", NS))
        if "/abs/" not in raw_id:
            continue  # arXiv returns an error "entry" for bad queries
        full = raw_id.split("/abs/")[-1]
        arxiv_id = re.sub(r"v\d+$", "", full)
        pdf = ""
        for ln in e.findall("a:link", NS):
            if ln.get("title") == "pdf":
                pdf = ln.get("href", "")
        primary = e.find("x:primary_category", NS)
        papers.append(
            {
                "id": arxiv_id,
                "title": _clean(e.findtext("a:title", "", NS)),
                "authors": [_clean(a.findtext("a:name", "", NS)) for a in e.findall("a:author", NS)],
                "abstract": _clean(e.findtext("a:summary", "", NS)),
                "published": _clean(e.findtext("a:published", "", NS))[:10],
                "categories": [c.get("term", "") for c in e.findall("a:category", NS)],
                "primary": primary.get("term", "") if primary is not None else "",
                "url": f"https://arxiv.org/abs/{arxiv_id}",
                "pdf": pdf or f"https://arxiv.org/pdf/{arxiv_id}",
            }
        )
    return papers


def build_query(q: str, cats: str = "", mode: str = "and", since_months: int = 0) -> str:
    """AND of the key terms first (precise); OR fallback (broad) when AND returns too little.

    since_months > 0 adds a day-granular `submittedDate` window (stable within a day, so the
    cache key does not churn every minute).
    """
    raw = re.findall(r"[A-Za-z0-9]+", q)
    terms = []
    for t in raw:
        if t.lower() not in STOP and len(t) > 1 and t.lower() not in [x.lower() for x in terms]:
            terms.append(t)
    if not terms:  # everything was short or a stopword: still only use safe alphanumeric terms
        for t in raw:
            if t.lower() not in [x.lower() for x in terms]:
                terms.append(t)
    terms = terms[:5] or ["research"]
    joiner = " AND " if mode == "and" else " OR "
    expr = "(" + joiner.join(f"all:{t}" for t in terms) + ")"
    cat_list = [c for c in re.split(r"[,\s]+", cats) if c]
    if cat_list:
        expr += " AND (" + " OR ".join(f"cat:{c}" for c in cat_list) + ")"
    if since_months:
        span = min(120, max(1, int(since_months))) * 30.44 * 86400
        start = time.gmtime(time.time() - span)
        expr += (
            " AND submittedDate:["
            + time.strftime("%Y%m%d0000", start)
            + " TO "
            + time.strftime("%Y%m%d2359", time.gmtime())
            + "]"
        )
    return expr


def _http(url: str) -> str:
    import urllib.error
    import urllib.request

    global _last_call
    req = urllib.request.Request(url, headers={"User-Agent": "arxie/0.1 (open-source; local use)"})
    last_err: Exception | None = None
    for attempt in range(2):
        with _lock:  # serialise + space out calls
            wait = MIN_GAP - (time.time() - _last_call)
            if wait > 0:
                time.sleep(wait)
            _last_call = time.time()
        try:
            with urllib.request.urlopen(req, timeout=25) as r:
                return r.read().decode("utf-8", "replace")
        except urllib.error.HTTPError as e:
            last_err = e
            if e.code not in (429, 500, 502, 503):
                break
        except (urllib.error.URLError, TimeoutError, OSError) as e:
            last_err = e
    raise ArxivError(
        f"Could not reach arXiv ({last_err}). Check your connection, or run with RC_OFFLINE=1 for demo data."
    )


def _fetch(query: str, limit: int) -> tuple[list[dict], str]:
    import urllib.parse

    key = f"arxiv:{query}:{limit}"
    hit = cache.get(key, CACHE_TTL)
    if hit is not None:
        return hit, "cache"
    params = urllib.parse.urlencode(
        {"search_query": query, "start": 0, "max_results": limit, "sortBy": "relevance", "sortOrder": "descending"}
    )
    papers = parse(_http(f"{_api()}?{params}"))
    cache.put(key, papers, CACHE_TTL)
    return papers, "arxiv"


def search(
    q: str, n: int = 15, cats: str = "", offline: bool = False, since_months: int = 0
) -> tuple[list[dict], str]:
    """Return (candidate papers, source). Over-fetches so our own ranking has room to improve on arXiv's.

    since_months keeps only papers submitted in the last N months (0 = any time).
    """
    if offline or os.environ.get("RC_OFFLINE") == "1":
        with open(FIXTURE, encoding="utf-8") as f:
            return parse(f.read()), "demo"
    since_months = max(0, min(120, int(since_months or 0)))
    limit = min(100, max(30, n * 3))
    papers, source = _fetch(build_query(q, cats, "and", since_months), limit)
    if len(papers) < n:  # too narrow: broaden to OR and merge
        more, src2 = _fetch(build_query(q, cats, "or", since_months), limit)
        seen = {p["id"] for p in papers}
        papers += [p for p in more if p["id"] not in seen]
        if src2 == "arxiv":
            source = "arxiv"
    return papers, source
