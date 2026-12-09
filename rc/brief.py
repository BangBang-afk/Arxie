"""Extractive research brief: consensus, tensions, gaps and a suggested reading order.

No model and no network. Everything here is derived from metadata, cluster labels, shared
benchmarks and the instant summaries, so quick mode can finish with a real brief. The result is
marked ``mode="extractive"`` and the UI labels it, so it is never mistaken for model-written prose.
"""
from __future__ import annotations

import re
import time
from collections import Counter

from .text import clip

MAX_READING_ORDER = 10
_GAIN = re.compile(r"\b(improv\w*|outperform\w*|reduc\w*|gain\w*|better|higher|stronger)\b", re.I)


def _summary(p: dict) -> dict:
    return p.get("summary") or {}


def _labels(clusters: list[dict]) -> dict[int, str]:
    labels: dict[int, str] = {}
    for c in clusters:
        label = str(c.get("label") or "")
        if not label or "mixed theme" in label.lower() or "unlabelled" in label.lower():
            label = "other topics"
        labels[c["id"]] = label
    return labels


def _themes(papers: list[dict], labels: dict[int, str]) -> list[tuple[str, int]]:
    counts = Counter(p.get("cluster") for p in papers)
    return [(labels.get(cid, "Unlabelled theme"), n) for cid, n in counts.most_common()]


def _shared_benchmarks(papers: list[dict]) -> list[str]:
    counts = Counter(b for p in papers for b in _summary(p).get("benchmarks", []))
    return [b for b, n in counts.most_common() if n >= 2]


def _join(items: list[str], limit: int = 3) -> str:
    items = [str(x) for x in items[:limit] if x]
    if not items:
        return ""
    if len(items) == 1:
        return items[0]
    return ", ".join(items[:-1]) + " and " + items[-1]


def _next_queries(query: str, themes: list[tuple[str, int]], shared: list[str],
                  papers: list[dict]) -> list[str]:
    """Follow-up searches that need no model: narrow to a theme, or ask for benchmarks."""
    base = " ".join(str(query).split())
    out: list[str] = []

    def add(text: str) -> None:
        text = " ".join(text.split())
        if text and len(text) <= 200 and text not in out:
            out.append(text)

    for name, _ in themes[:4]:
        low = name.lower()
        if low == "other topics" or low in base.lower():
            continue
        add(f"{base} {name}")
    if len(papers) >= 3 and not shared:
        add(f"{base} benchmark")
    return out[:3]


def _reading_order(papers: list[dict], clusters: list[dict]) -> list[str]:
    """Closest match first, then the best paper from each theme, then everything by relevance."""
    order: list[str] = []
    seen: set[str] = set()
    if not papers:
        return order
    top = max(papers, key=lambda p: p.get("score", 0))
    order.append(top["id"])
    seen.add(top["id"])
    for c in clusters:
        group = [p for p in papers if p.get("cluster") == c["id"]]
        if not group:
            continue
        best = max(group, key=lambda p: p.get("score", 0))
        if best["id"] not in seen:
            order.append(best["id"])
            seen.add(best["id"])
    for p in sorted(papers, key=lambda x: x.get("score", 0), reverse=True):
        if p["id"] not in seen:
            order.append(p["id"])
            seen.add(p["id"])
    return order[:MAX_READING_ORDER]


def build(query: str, papers: list[dict], clusters: list[dict]) -> dict:
    """Return an extractive report shaped like the agent's synthesis event."""
    if not papers:
        return {"overview": "", "consensus": [], "tensions": [], "gaps": [],
                "reading_order": [], "next_queries": [], "mode": "extractive"}

    total = len(papers)
    weak_n = sum(1 for p in papers if p.get("weak"))
    core = [p for p in papers if not p.get("weak")] or papers
    labels = _labels(clusters)
    themes = _themes(core, labels)
    theme_names = [name for name, _ in themes]
    named = [x for x in theme_names if x != "other topics"] or theme_names
    shared = _shared_benchmarks(core)
    top = max(core, key=lambda p: p.get("score", 0))
    n = len(core)

    theme_word = "theme" if len(themes) == 1 else "themes"
    if weak_n:
        overview = (f"{total} results: {n} relevant papers grouped into {len(themes)} {theme_word}; "
                    f"{weak_n} weak match{'es' if weak_n != 1 else ''} excluded from this brief.")
    else:
        overview = (f"{n} papers matched for “{clip(query, 80)}” and were grouped into "
                    f"{len(themes)} {theme_word}.")
    if themes:
        if themes[0][0] == "other topics":
            overview += f" The largest group is a mixed set of {themes[0][1]} papers."
        else:
            overview += f" The largest is {themes[0][0]} ({themes[0][1]} papers)."
    overview += f" The closest match is “{clip(top.get('title', 'Untitled'), 90)}”."
    if shared:
        overview += f" Shared evaluation grounds include {_join(shared[:3])}."
    overview += " This brief is extracted from abstracts by rules; no model was used."

    consensus: list[str] = []
    if n > 1:
        if shared:
            consensus.append(f"Shared evaluation grounds: {_join(shared[:3])}.")
        gains = sum(1 for p in core
                    if _GAIN.search(" ".join(str(_summary(p).get(k, "")) for k in ("tldr", "results"))))
        if gains >= max(2, int(0.6 * n)):
            consensus.append("Most papers report gains over a baseline; metrics and baselines vary, "
                             "so the sizes are not directly comparable.")
        if len(themes) > 1 and themes[0][1] >= max(2, int(0.6 * n)):
            consensus.append(f"The main thread is {themes[0][0]}; the remaining papers branch into "
                             f"{_join(named[1:3])}.")

    tensions: list[str] = []
    if len(themes) > 1 and themes[0][1] < 0.7 * n:
        tensions.append(f"The set splits across {_join(named[:3])}; no single theme covers "
                        "most of the papers.")
    elif len(themes) > 1:
        tensions.append(f"A minority thread ({theme_names[1]}) takes a different approach from the "
                        f"main theme ({theme_names[0]}).")
    for b in shared:
        highlighted = {h for p in core if b in _summary(p).get("benchmarks", [])
                       for h in _summary(p).get("highlights", [])}
        if len(highlighted) >= 2:
            tensions.append(f"Papers mentioning {b} highlight different headline numbers; their "
                            "setups are not directly comparable.")
            break

    gaps: list[str] = []
    singles = [name for name, count in themes if count == 1 and name != "other topics"]
    if singles:
        gaps.append(f"Single-paper themes ({_join(singles, 2)}) need more evidence before they can be "
                    "treated as established.")
    if n >= 3 and not shared:
        gaps.append("No benchmark is shared across papers, so cross-paper comparison is limited.")
    if themes and themes[0][1] >= 0.8 * n and n >= 5:
        gaps.append(f"The result set is concentrated in {themes[0][0]}; adjacent approaches may be "
                    "missing.")
    newest = max((str(p.get("published", ""))[:4] for p in core), default="")
    if newest.isdigit() and int(newest) <= time.gmtime().tm_year - 2:
        gaps.append(f"The newest paper is from {newest}; widen the recency window or run a newer "
                    "search.")
    uncovered = sum(1 for p in core if not _summary(p).get("benchmarks"))
    if uncovered > 0 and n >= 3:
        gaps.append(f"{uncovered} of {n} papers do not name a benchmark in the abstract.")
    gaps.append("Only abstracts were read; limitations, ablations and failure cases are not covered.")

    return {
        "overview": overview,
        "consensus": consensus[:4],
        "tensions": tensions[:4],
        "gaps": gaps[:5],
        "reading_order": _reading_order(core, clusters),
        "next_queries": _next_queries(query, themes, shared, core),
        "mode": "extractive",
    }
