"""Tokenising helpers shared by ranking, clustering and summarising."""
from __future__ import annotations

import re
from collections import Counter

STOP = set(
    """a an the and or of to in on for with by from as at is are was were be been being this that these
    those it its we our us they their can could may might will would should than then so such not no nor
    but if into over under between across via using use used based new paper propose proposes proposed
    present presents show shows shown also however while which who whom what when where how both each more
    most other some any all one two three first among within without towards toward through per et al
    etc there here has have had do does did only well often many much very further recent recently
    novel approach method methods results result work works study studies problem existing own demo""".split()
)

_WORD = re.compile(r"[a-z0-9]+")


def stem(w: str) -> str:
    """Very light suffix stripping. Consistent for queries and documents, not linguistically perfect.

    Ordered rules; the extra -ers/-al/-er/-es/eve cases conflate retrieval / retriever / retrieves /
    retrieved / retrieval, which matters for real queries. Suffix stripping is intentionally shallow
    (no Porter): consistent is enough for BM25/TF-IDF, and it stays pure-stdlib and fast.
    """
    if len(w) > 5 and w.endswith("ies"):
        return w[:-3] + "y"
    if len(w) > 5 and w.endswith("ing"):
        return w[:-3]
    if len(w) > 4 and w.endswith("ed"):
        return w[:-2]
    if len(w) > 6 and w.endswith("ers"):
        return w[:-3]
    if len(w) > 6 and w.endswith("al"):
        return w[:-2]
    if len(w) > 5 and w.endswith("er"):
        return w[:-2]
    if len(w) > 5 and w.endswith("eve"):
        return w[:-1]
    if len(w) > 4 and w.endswith("es"):
        return w[:-2]
    if len(w) > 3 and w.endswith("s") and not w.endswith(("ss", "us", "is")):
        return w[:-1]
    return w


def tokens(text: str) -> list[str]:
    """Lowercased, stop-word-free, lightly stemmed tokens. Hyphenated words are split."""
    return [stem(w) for w in _WORD.findall(text.lower()) if len(w) > 1 and w not in STOP]


def bigrams(toks: list[str]) -> list[str]:
    return [a + " " + b for a, b in zip(toks, toks[1:])]


def surface_map(texts: list[str]) -> dict[str, str]:
    """stem -> most common original word, so cluster labels read like English."""
    seen: dict[str, Counter] = {}
    for t in texts:
        for w in _WORD.findall(t.lower()):
            if len(w) > 1 and w not in STOP:
                seen.setdefault(stem(w), Counter())[w] += 1
    return {s: c.most_common(1)[0][0] for s, c in seen.items()}


def clip(text: str, n: int) -> str:
    """Trim to n characters at a word boundary."""
    text = " ".join(text.split())
    if len(text) <= n:
        return text
    cut = text[:n].rsplit(" ", 1)[0].rstrip(",;:- ")
    return cut + "…"
