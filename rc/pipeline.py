"""search -> rank -> cluster -> summarise, as a generator of (event, payload) so the UI can render progressively.

Events:  papers     ranked papers with instant heuristic summaries, clusters and map coordinates
         summaries {paper_id: summary} as each LLM batch returns (only when an LLM is configured)
         synthesis  {overview, consensus, tensions, gaps, reading_order}; extractive without a model
         warning   non-fatal problems (e.g. embeddings failed, fell back to lexical ranking)
         done      timing
"""
from __future__ import annotations

import time
import os

from . import arxiv, brief, cluster, embed, llm, rank, scholar, summarize, verify
from .text import clip, tokens

BATCH = 5


def run(q: str, n: int = 15, cats: str = "", offline: bool = False, since_months: int = 0):
    t0 = time.time()
    cand, source = arxiv.search(q, n, cats, offline, since_months)
    if not cand:
        yield "papers", {"query": q, "source": source, "papers": [], "clusters": [], "took_ms": _ms(t0)}
        yield "done", {"took_ms": _ms(t0)}
        return

    emb = None
    if embed.enabled():
        try:
            emb = embed.scores(q, cand)
        except Exception as e:  # noqa: BLE001 - any failure should degrade, not break the search
            yield "warning", {"msg": f"Embeddings unavailable, used lexical ranking ({_brief(e)})"}
    influence = None
    if scholar.enrich_enabled() and source != "demo":
        try:
            scholar.enrich(cand)
            influence = {p["id"]: p.get("citations", 0) for p in cand}
        except Exception as e:  # noqa: BLE001 - citation data is optional
            yield "warning", {"msg": f"Citation data unavailable, kept relevance ranking ({_brief(e)})"}
    payload, top = analyze(q, cand, n, source, emb, t0, influence)
    yield "papers", payload
    papers, clusters = payload["papers"], payload["clusters"]

    if llm.enabled():
        sent_synthesis = False
        for event in _llm_stage(top, papers, clusters):
            if event[0] == "synthesis":
                sent_synthesis = True
            yield event
        if not sent_synthesis:
            yield "synthesis", brief.build(q, papers, clusters)
    else:
        yield "synthesis", brief.build(q, papers, clusters)
    yield "done", {"took_ms": _ms(t0)}


def analyze(
    q: str,
    cand: list[dict],
    n: int,
    source: str,
    emb: list[float] | None = None,
    t0: float | None = None,
    influence: dict[str, float] | None = None,
):
    """Rank + cluster + instant summaries for a set of candidate papers. Shared by the quick pipeline and the agent."""
    t0 = t0 or time.time()
    scores, order, reasons = rank.rank_detailed(q, cand, emb, influence)

    # Relevance floor: hide zero-score papers when there are enough matches. If we must dip into them
    # to fill n, keep them and flag them as weak matches so the UI can say so.
    positive = [i for i in order if scores[i] > 0]
    if len(positive) >= n:
        picked = positive[:n]
    else:
        picked = positive + [i for i in order if scores[i] <= 0][: n - len(positive)]
    weak = {i for i in picked if scores[i] <= 0}
    top = [cand[i] for i in picked]
    top_scores = [scores[i] for i in picked]

    # Clustering uses equal title/abstract weight (titles carry the theme); ranking keeps title double weight.
    docs = [tokens(p["title"]) + tokens(p["abstract"]) for p in top]
    clusters, assign, coords = cluster.build(
        [p["title"] + " " + p["abstract"] for p in top],
        docs,
        frozenset(tokens(q)),
        titles=[p["title"] for p in top],
    )
    papers = []
    for p, sc, c, (x, y), i in zip(top, top_scores, assign, coords, picked):
        item = {
            "id": p["id"],
            "title": p["title"],
            "authors": p["authors"][:8],
            "n_authors": len(p["authors"]),
            "published": p["published"],
            "categories": p["categories"][:4],
            "primary": p["primary"],
            "url": p["url"],
            "pdf": p["pdf"],
            "score": round(sc, 3),
            "cluster": c,
            "x": round(x, 4),
            "y": round(y, 4),
            "summary": summarize.heuristic(p),
            "why": reasons[i],
        }
        if i in weak:
            item["weak"] = True
        if "citations" in p:
            item["citations"] = int(p.get("citations") or 0)
            item["influential"] = int(p.get("influential") or 0)
        papers.append(item)
    _mark_trending(papers)
    payload = {
        "query": q,
        "source": source,
        "n_candidates": len(cand),
        "ranker": ("hybrid+embeddings" if emb else "hybrid") + ("+citations" if influence else ""),
        "llm": llm.enabled(),
        "papers": papers,
        "clusters": clusters,
        "took_ms": _ms(t0),
    }
    return payload, top


def _llm_stage(top: list[dict], papers: list[dict], clusters: list[dict]):
    batches = [
        [{"id": p["id"], "title": p["title"], "abstract": clip(p["abstract"], 1800)} for p in top[i : i + BATCH]]
        for i in range(0, len(top), BATCH)
    ]
    merged: dict[str, dict] = {}
    workers = max(1, int(os.environ.get("RC_LLM_WORKERS", "4")))
    warned = False
    from concurrent.futures import ThreadPoolExecutor, as_completed

    with ThreadPoolExecutor(max_workers=workers) as ex:
        futs = [ex.submit(llm.summarize_batch, b) for b in batches]
        for f in as_completed(futs):
            try:
                got = f.result()
            except Exception as e:  # noqa: BLE001
                if not warned:
                    warned = True
                    yield "warning", {"msg": f"LLM summaries failed for some papers ({_brief(e)}); showing instant summaries"}
                continue
            merged.update(got)
            if got:
                yield "summaries", got
    if not merged:
        return
    theme = {c["id"]: c["label"] for c in clusters}
    items = []
    for i, p in enumerate(papers, 1):
        s = merged.get(p["id"]) or p["summary"]
        items.append({"n": i, "title": p["title"], "tldr": s.get("tldr", ""), "theme": theme.get(p["cluster"], "")})
    try:
        synth = llm.synthesize(items)
    except Exception as e:  # noqa: BLE001
        yield "warning", {"msg": f"Synthesis unavailable ({_brief(e)})"}
        return
    report_text = " ".join(str(x) for k in ("consensus", "tensions", "gaps") for x in synth.get(k, []))
    bad = verify.unsupported(report_text, "\n".join(p["abstract"] for p in top))
    if bad:
        synth["unverified_numbers"] = bad[:6]
        yield "warning", {"msg": f"Brief mentions numbers not found in the abstracts: {', '.join(bad[:4])}"}
    yield "synthesis", synth


def _ms(t0: float) -> int:
    return int((time.time() - t0) * 1000)


def _mark_trending(papers: list[dict]) -> None:
    """Flag recent papers in the top citation quartile of this result set (needs S2 enrichment)."""
    cutoff = time.strftime("%Y-%m-%d", time.gmtime(time.time() - 2 * 365.25 * 86400))
    recent = [p for p in papers if p.get("citations") and (p.get("published") or "") >= cutoff]
    if len(recent) < 4:
        return
    values = sorted(p["citations"] for p in recent)
    cut = values[int(len(values) * 0.75)]
    for p in recent:
        if p["citations"] >= max(5, cut):
            p["trending"] = True


def _brief(e: Exception) -> str:
    return " ".join(str(e).split())[:120] or e.__class__.__name__
