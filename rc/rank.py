"""Relevance ranking. Zero-dependency hybrid (BM25 + TF-IDF cosine + phrase match); embeddings optional."""
from __future__ import annotations

import math
import re
from collections import Counter

from .text import bigrams, tokens

Vec = dict[str, float]


def doc_tokens(p: dict) -> list[str]:
    return tokens(p["title"]) * 2 + tokens(p["abstract"])  # title counts double


def idf_table(docs: list[list[str]]) -> dict[str, float]:
    n = len(docs)
    df: Counter = Counter()
    for d in docs:
        df.update(set(d))
    return {t: math.log(1 + (n - c + 0.5) / (c + 0.5)) for t, c in df.items()}


def tfidf(docs: list[list[str]], idf: dict[str, float] | None = None) -> tuple[list[Vec], dict[str, float]]:
    idf = idf or idf_table(docs)
    out = []
    for d in docs:
        tf = Counter(d)
        v = {t: (1 + math.log(c)) * idf.get(t, 0.0) for t, c in tf.items()}
        out.append(normalize(v))
    return out, idf


def normalize(v: Vec) -> Vec:
    n = math.sqrt(sum(x * x for x in v.values()))
    return {k: x / n for k, x in v.items()} if n else v


def dot(a: Vec, b: Vec) -> float:
    if len(a) > len(b):
        a, b = b, a
    return sum(x * b.get(k, 0.0) for k, x in a.items())


def bm25(q: list[str], docs: list[list[str]], k1: float = 1.4, b: float = 0.75) -> list[float]:
    n = len(docs)
    avgdl = (sum(len(d) for d in docs) / n) if n else 1.0
    df: Counter = Counter()
    for d in docs:
        df.update(set(d))
    out = []
    for d in docs:
        tf, dl, s = Counter(d), len(d), 0.0
        for t in set(q):
            if t in tf:
                idf = math.log(1 + (n - df[t] + 0.5) / (df[t] + 0.5))
                s += idf * tf[t] * (k1 + 1) / (tf[t] + k1 * (1 - b + b * dl / (avgdl or 1)))
        out.append(s)
    return out


def _unit(xs: list[float]) -> list[float]:
    m = max(xs) if xs else 0
    return [x / m for x in xs] if m > 0 else [0.0 for _ in xs]


def _signals(
    query: str,
    papers: list[dict],
    emb_scores: list[float] | None = None,
    influence: dict[str, float] | None = None,
) -> tuple[list[float], dict, list[str], list[list[str]]]:
    """Score every paper once and return the parts, so callers can explain the result.

    `influence` is an optional per-id citation signal (0..n). It nudges the final score by at most
    6%, so relevance still leads and citation counts only break near-ties.
    """
    q = tokens(query)
    docs = [doc_tokens(p) for p in papers]
    lex = _unit(bm25(q, docs))
    vecs, idf = tfidf(docs)
    qv = normalize({t: (1 + math.log(c)) * idf.get(t, 0.0) for t, c in Counter(q).items()})
    cos = _unit([dot(qv, v) for v in vecs])
    qbi = set(bigrams(q))
    phrase = [
        (len(qbi & set(bigrams(tokens(p["title"] + " " + p["abstract"])))) / len(qbi)) if qbi else 0.0
        for p in papers
    ]
    score = [0.55 * a + 0.30 * b + 0.15 * c for a, b, c in zip(lex, cos, phrase)]
    emb = None
    if emb_scores:
        emb = _unit([max(0.0, x) for x in emb_scores])
        score = [0.4 * s + 0.6 * x for s, x in zip(score, emb)]
    inf = None
    if influence:
        inf = _unit([max(0.0, influence.get(p["id"], 0.0)) for p in papers])
        score = [0.94 * s + 0.06 * x for s, x in zip(score, inf)]
    return score, {"lex": lex, "cos": cos, "phrase": phrase, "emb": emb, "inf": inf}, q, docs


def rank(
    query: str,
    papers: list[dict],
    emb_scores: list[float] | None = None,
    influence: dict[str, float] | None = None,
) -> tuple[list[float], list[int]]:
    """Return (score in 0..1 per paper, indices best-first).

    `influence` is an optional per-id citation signal (0..n). It nudges the final score by at most
    6%, so relevance still leads and citation counts only break near-ties.
    """
    score, _, _, _ = _signals(query, papers, emb_scores, influence)
    order = sorted(range(len(papers)), key=lambda i: -score[i])  # stable: ties keep arXiv's order
    return score, order


def rank_detailed(
    query: str,
    papers: list[dict],
    emb_scores: list[float] | None = None,
    influence: dict[str, float] | None = None,
) -> tuple[list[float], list[int], list[dict]]:
    """Same ranking as rank(), plus a reason per paper: matched query words and the score parts.

    `terms` keeps the words as the user typed them (not the stems), because they are shown in the UI.
    """
    score, parts, _, docs = _signals(query, papers, emb_scores, influence)
    order = sorted(range(len(papers)), key=lambda i: -score[i])
    wanted: list[tuple[str, str]] = []
    seen: set[str] = set()
    for word in re.findall(r"[A-Za-z0-9]+", query):
        stems = tokens(word)
        if stems and stems[0] not in seen:
            seen.add(stems[0])
            wanted.append((word.lower(), stems[0]))
    have = [set(d) for d in docs]
    reasons = []
    for i in range(len(papers)):
        reason = {
            "terms": [w for w, s in wanted if s in have[i]][:6],
            "lex": round(parts["lex"][i], 2),
            "cos": round(parts["cos"][i], 2),
            "phrase": round(parts["phrase"][i], 2),
        }
        if parts["emb"] is not None:
            reason["emb"] = round(parts["emb"][i], 2)
        if parts["inf"] is not None:
            reason["cite"] = round(parts["inf"][i], 2)
        reasons.append(reason)
    return score, order, reasons
