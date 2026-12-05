"""Optional dense embeddings through any OpenAI-compatible /embeddings endpoint (OpenAI, Ollama, vLLM, ...).

Enable with RC_EMBED_URL (base URL, e.g. https://api.openai.com/v1 or http://localhost:11434/v1) and
RC_EMBED_MODEL. RC_EMBED_KEY is optional (local servers usually need none).
Vectors are cached on disk per paper id + model, so each paper is embedded at most once.
"""
from __future__ import annotations

import json
import math
import os

from . import cache


def enabled() -> bool:
    return bool(os.environ.get("RC_EMBED_URL") and os.environ.get("RC_EMBED_MODEL"))


def _post(texts: list[str]) -> list[list[float]]:
    import urllib.request

    url = os.environ["RC_EMBED_URL"].rstrip("/") + "/embeddings"
    headers = {"Content-Type": "application/json"}
    if os.environ.get("RC_EMBED_KEY"):
        headers["Authorization"] = "Bearer " + os.environ["RC_EMBED_KEY"]
    body = json.dumps({"model": os.environ["RC_EMBED_MODEL"], "input": texts}).encode()
    with urllib.request.urlopen(urllib.request.Request(url, body, headers), timeout=60) as r:
        data = json.load(r)["data"]
    return [d["embedding"] for d in sorted(data, key=lambda d: d["index"])]


def cosine(a: list[float], b: list[float]) -> float:
    na, nb = math.sqrt(sum(x * x for x in a)), math.sqrt(sum(x * x for x in b))
    return sum(x * y for x, y in zip(a, b)) / (na * nb) if na and nb else 0.0


def scores(query: str, papers: list[dict]) -> list[float]:
    """Cosine similarity of the query to each paper (title + abstract)."""
    model = os.environ["RC_EMBED_MODEL"]
    vecs: dict[int, list[float]] = {}
    missing = []
    for i, p in enumerate(papers):
        hit = cache.get(f"emb:{model}:{p['id']}")
        if hit is not None:
            vecs[i] = hit
        else:
            missing.append(i)
    for s in range(0, len(missing), 32):  # batch to keep requests small
        chunk = missing[s : s + 32]
        out = _post([papers[i]["title"] + ". " + papers[i]["abstract"] for i in chunk])
        for i, v in zip(chunk, out):
            vecs[i] = v
            cache.put(f"emb:{model}:{papers[i]['id']}", v, 30 * 24 * 3600)
    qv = _post([query])[0]
    return [cosine(qv, vecs[i]) for i in range(len(papers))]
