"""Read the introduction and results of an arXiv paper from its HTML page.

The project's biggest limitation is that summaries only see the abstract. This module fetches the
publisher's own HTML (https://arxiv.org/html/<id>, ar5iv as a fallback) and keeps only a few named
sections: the introduction and the results/experiments. It is read-only and polite: it reuses the
arXiv client's 3 s request gap and 24 h cache, and it refuses anything that is not an arXiv id.
"""
from __future__ import annotations

import os
from html.parser import HTMLParser

from . import arxiv, cache
from .text import clip

CACHE_TTL = 24 * 3600
MAX_INTRO = 2200
MAX_RESULTS = 2200
MAX_SECTIONS = 8
INTRO = ("introduc",)
RESULTS = ("result", "experiment", "evaluat", "benchmark")
NOT_INTRO = ("method", "related", "background", "approach", "preliminar", "abstract")


class FullTextError(RuntimeError):
    pass


def _name(heading: str) -> str:
    name = heading or ""
    name = "".join(ch if ch.isalpha() or ch == " " else " " for ch in name.lower())
    return " ".join(name.split())


class _Reader(HTMLParser):
    """Collect (section heading, paragraph) pairs, ignoring navigation, scripts and figures."""

    SKIP = frozenset({"script", "style", "nav", "header", "footer", "annotation", "svg", "figure"})
    HEADINGS = frozenset({"h1", "h2", "h3"})
    BLOCKS = frozenset({"p", "li"})

    def __init__(self) -> None:
        super().__init__(convert_charrefs=True)
        self.heading = ""
        self.blocks: list[tuple[str, str]] = []
        self._skip = 0
        self._in_heading = False
        self._block = ""
        self._text: list[str] = []
        self._head: list[str] = []

    def handle_starttag(self, tag: str, attrs) -> None:
        if tag in self.SKIP:
            self._skip += 1
            return
        if self._skip:
            return
        if tag in self.HEADINGS:
            self._flush()
            self._in_heading = True
        elif tag in self.BLOCKS:
            self._flush()
            self._block = tag

    def handle_endtag(self, tag: str) -> None:
        if tag in self.SKIP:
            self._skip = max(0, self._skip - 1)
            return
        if self._skip:
            return
        if tag in self.HEADINGS:
            self.heading = clip(" ".join(self._head), 120)
            self._head = []
            self._in_heading = False
        elif tag == self._block:
            self._flush()
            self._block = ""

    def handle_data(self, data: str) -> None:
        if self._skip or not data.strip():
            return
        if self._in_heading:
            self._head.append(data)
        elif self._block:
            self._text.append(data)

    def _flush(self) -> None:
        text = clip(" ".join(self._text), 6000)
        self._text = []
        if len(text) > 40:
            self.blocks.append((self.heading, text))

    def close(self) -> None:
        super().close()
        self._flush()


def extract(page: str, pid: str = "") -> dict:
    """Pure: turn an arXiv HTML page into {id, intro, results, sections, source}. No network."""
    reader = _Reader()
    reader.feed(page)
    reader.close()

    groups: list[tuple[str, list[str]]] = []
    for heading, text in reader.blocks:
        name = _name(heading)
        if not groups or groups[-1][0] != name:
            groups.append((name, []))
        groups[-1][1].append(text)
    sections = []
    for name, _ in groups:
        if name and name not in sections:
            sections.append(name)

    if not any(name for name, _ in groups):  # no headings: the first paragraphs are all we have
        joined = " ".join(t for _, ts in groups for t in ts)
        return {"id": pid, "intro": clip(joined, MAX_INTRO), "results": "", "sections": [],
                "source": "arxiv-html"}

    def pick(cues: tuple[str, ...]) -> list[str]:
        for name, ts in groups:
            if any(c in name for c in cues):
                return ts
        return []

    intro = pick(INTRO)
    if not intro:
        for name, ts in groups:
            if name and not any(b in name for b in NOT_INTRO):
                intro = ts
                break
    results = pick(RESULTS)
    if results is intro:  # one section covers both, e.g. "Introduction and results"
        results = []
    return {
        "id": pid,
        "intro": clip(" ".join(intro), MAX_INTRO),
        "results": clip(" ".join(results), MAX_RESULTS),
        "sections": sections[:MAX_SECTIONS],
        "source": "arxiv-html",
    }


def _fetch(url: str) -> str:
    """One polite page fetch; shares arXiv's 3 s gap and retry. Tests patch this."""
    return arxiv._http(url)


def get(pid: str) -> dict:
    """Fetch (or read from cache) the intro and results for one paper id. Raises FullTextError."""
    pid = (pid or "").strip().rstrip("/")
    if not arxiv.is_id(pid):
        raise FullTextError(f"not an arXiv id: {pid!r}")
    if os.environ.get("RC_OFFLINE") == "1":
        raise FullTextError("full text needs live arXiv; offline mode has abstracts only")
    key = f"fulltext:{pid}"
    hit = cache.get(key, CACHE_TTL)
    if hit is not None:
        return hit
    last: Exception | None = None
    for base in ("https://arxiv.org/html/", "https://ar5iv.labs.arxiv.org/html/"):
        try:
            page = _fetch(base + pid)
        except arxiv.ArxivError as e:
            last = e
            continue
        if len(page) < 200:
            continue
        doc = extract(page, pid)
        if doc["intro"] or doc["results"]:
            cache.put(key, doc, CACHE_TTL)
            return doc
        last = FullTextError("the HTML page had no readable sections")
    detail = " ".join(str(last or "").split())[:120]
    raise FullTextError(f"could not read the full text ({detail})")
