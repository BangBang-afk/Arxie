"""Group papers into themes and lay them out in 2-D (the "reading map"). Pure Python, deterministic.

- Spherical k-means on TF-IDF vectors with farthest-first initialisation.
- Cluster labels: the terms/bigrams most distinctive to each cluster.
- Layout: classical MDS (top-2 eigenvectors by power iteration) of cosine distances; fine for <= ~100 papers.
"""
from __future__ import annotations

import math
from collections import Counter

from .rank import Vec, dot, normalize, tfidf
from .text import bigrams, surface_map, tokens


MAX_K = 9  # static/index.html cycles its palette, but keeps at least this many distinct colours

# Words that make a useless cluster label ("questions", "documents", ...). Rejected outright, and also
# dropped when they occur in more than 60% of all papers (see label_clusters).
LABEL_BAN = frozenset(
    """question questions answer answers document documents time whether paper papers study studies
    method methods approach approaches result results work works using use used based new novel demo
    one two three first also however many much more most other some any all can may""".split()
)


def choose_k(n: int) -> int:
    """About one theme per 1.5 papers, capped at 9. Small result sets still get 2-3 themes."""
    if n < 4:
        return 1
    return max(2, min(MAX_K, round(n / 1.5)))


def kmeans(vecs: list[Vec], k: int, iters: int = 20) -> list[int]:
    n = len(vecs)
    if k <= 1 or n <= k:
        return list(range(n)) if n <= k and k > 1 else [0] * n
    centers = [vecs[0]]
    while len(centers) < k:  # farthest-first: spread initial centres out
        far = min(range(n), key=lambda i: max(dot(vecs[i], c) for c in centers))
        centers.append(vecs[far])
    assign = [-1] * n
    for _ in range(iters):
        new = [max(range(k), key=lambda c: dot(v, centers[c])) for v in vecs]
        if new == assign:
            break
        assign = new
        for c in range(k):
            members = [vecs[i] for i in range(n) if assign[i] == c]
            if members:
                acc: Counter = Counter()
                for m in members:
                    acc.update(m)
                centers[c] = normalize(dict(acc))
    return assign


def _banned(gram: str) -> bool:
    return any(w in LABEL_BAN for w in gram.split())


def _too_common_as_single_word(gram: str, gdf: Counter, n: int) -> bool:
    """A one-word label has to be distinctive; phrases can carry shared words ('bad context')."""
    if " " in gram:
        return False
    return gdf[gram] > max(2, n // 20)


def label_clusters(
    texts: list[str], assign: list[int], k: int, exclude: frozenset = frozenset(), titles: list[str] | None = None
) -> list[str]:
    """Name each cluster from its *titles* (the abstract is full of shared domain words).

    - Prefer bigrams that occur in at least 2 titles of the cluster.
    - Penalise any gram that occurs in more than 60% of the papers (generic).
    - Fall back to the most distinctive title word when the cluster is too small or too varied.
    """
    titles = titles or texts
    surf = surface_map(texts)
    n = len(texts)
    title_sets = []
    for t in titles:
        tk = [w for w in tokens(t) if w not in exclude and w not in LABEL_BAN]
        title_sets.append(set(tk) | set(bigrams(tk)))
    gdf: Counter = Counter()
    for g in title_sets:
        gdf.update(g)
    abs_df: Counter = Counter()
    for t in texts:
        abs_df.update({w for w in tokens(t) if w not in exclude and w not in LABEL_BAN})
    generic = 0.6 * n

    labels = []
    for c in range(k):
        idx = [i for i in range(n) if assign[i] == c]
        if not idx:
            labels.append(f"Theme {c + 1}")
            continue
        cdf: Counter = Counter()
        for i in idx:
            cdf.update(title_sets[i])
        need = 2 if len(idx) >= 3 else 1
        scored = []
        for g, cnt in cdf.items():
            if cnt < need or _banned(g):
                continue
            if gdf[g] > generic or abs_df[g] > generic:
                continue
            if _too_common_as_single_word(g, gdf, n):
                continue
            # coverage x exclusivity (inverse title document frequency); small bonus for phrases
            scored.append(((cnt / len(idx)) / (1.0 + gdf[g]) * (1.35 if " " in g else 1.0), cnt, g))
        scored.sort(key=lambda row: (-row[0], -row[1], row[2]))
        picked: list[str] = []
        for _, _, g in scored:
            words = set(g.split())
            if all(not (words & set(p.split())) for p in picked):
                picked.append(g)
            if len(picked) == 2:
                break
        if not picked:  # fallback: the single most distinctive title word in the cluster
            wc: Counter = Counter()
            for i in idx:
                for w in tokens(titles[i]):
                    if w not in exclude and w not in LABEL_BAN:
                        wc[w] += 1
            if wc:
                best = sorted(wc, key=lambda w: (-(wc[w] / (1.0 + gdf[w] + abs_df[w])), w))[0]
                # A word that only one paper in a 3-paper cluster uses does not describe the cluster.
                enough = len(idx) == 1 or wc[best] >= (len(idx) + 1) // 2
                if enough and gdf[best] <= generic and abs_df[best] <= generic and not _too_common_as_single_word(
                    best, gdf, n
                ):
                    picked = [best]
        if not picked:
            labels.append("Mixed theme" if len(idx) > 1 else f"Theme {c + 1}")
            continue
        pretty = [" ".join(surf.get(w, w) for w in g.split()) for g in picked]
        labels.append(" · ".join(pretty))
    return labels


def _matvec(m: list[list[float]], v: list[float]) -> list[float]:
    return [sum(a * b for a, b in zip(row, v)) for row in m]


def layout(vecs: list[Vec]) -> list[tuple[float, float]]:
    """2-D coordinates in [0.06, 0.94] via classical MDS."""
    n = len(vecs)
    if n == 0:
        return []
    if n == 1:
        return [(0.5, 0.5)]
    d2 = [[max(0.0, 2 - 2 * dot(vecs[i], vecs[j])) if i != j else 0.0 for j in range(n)] for i in range(n)]
    row = [sum(r) / n for r in d2]
    tot = sum(row) / n
    b = [[-0.5 * (d2[i][j] - row[i] - row[j] + tot) for j in range(n)] for i in range(n)]
    axes = []
    for seed in (3, 7):
        v = [((i * seed) % 11) + 1.0 + i * 1e-3 for i in range(n)]
        s = math.sqrt(sum(x * x for x in v))
        v = [x / s for x in v]
        lam = 0.0
        for _ in range(300):
            w = _matvec(b, v)
            lam_new = math.sqrt(sum(x * x for x in w))
            if lam_new < 1e-12:
                lam = 0.0
                break
            w = [x / lam_new for x in w]
            done = max(abs(x - y) for x, y in zip(w, v)) < 1e-9
            v, lam = w, lam_new
            if done:
                break
        axes.append([x * math.sqrt(lam) for x in v])
        for i in range(n):  # deflate so the next pass finds the second axis
            for j in range(n):
                b[i][j] -= lam * v[i] * v[j]
    xs, ys = axes
    span = max(max(xs) - min(xs), max(ys) - min(ys)) or 1.0
    cx, cy = (max(xs) + min(xs)) / 2, (max(ys) + min(ys)) / 2
    k = 0.88 / span  # uniform scale keeps distances honest
    return [(0.5 + (x - cx) * k, 0.5 + (y - cy) * k) for x, y in zip(xs, ys)]


def build(
    texts: list[str],
    docs_tokens: list[list[str]],
    exclude: frozenset = frozenset(),
    titles: list[str] | None = None,
) -> tuple[list[dict], list[int], list[tuple[float, float]]]:
    """Return (clusters, assignment per paper, coords per paper).
    `exclude` holds the query's own terms: every paper contains them, so they say nothing about sub-themes.
    `titles` is used for cluster labels; pass it so labels come from titles, not shared abstract vocabulary."""
    docs_tokens = [[w for w in d if w not in exclude] for d in docs_tokens]
    vecs, _ = tfidf(docs_tokens)
    k = choose_k(len(texts))
    assign = kmeans(vecs, k)
    k = max(assign) + 1 if assign else 0
    labels = label_clusters(texts, assign, k, exclude, titles)
    # renumber clusters by size so colour 0 is the biggest theme
    sizes = Counter(assign)
    order = sorted(range(k), key=lambda c: -sizes[c])
    remap = {old: new for new, old in enumerate(order)}
    assign = [remap[a] for a in assign]
    clusters = [{"id": remap[c], "label": labels[c], "size": sizes[c]} for c in range(k)]
    clusters.sort(key=lambda c: c["id"])
    return clusters, assign, layout(vecs)
