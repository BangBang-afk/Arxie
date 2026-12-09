"""Optional LLM layer through any OpenAI-compatible /chat/completions endpoint.

Enable with RC_LLM_URL (base URL) and RC_LLM_MODEL; RC_LLM_KEY is optional for local servers.
Works with OpenAI, OpenRouter, Ollama (http://localhost:11434/v1), LM Studio, vLLM, llama.cpp server...

Design for speed and cost: papers are summarised in small batches, in parallel, and the UI shows the instant
heuristic summaries first and upgrades each card as its batch returns. One extra call writes the cross-paper
synthesis (consensus / tensions / gaps). Everything is grounded in abstracts only and says so.
"""
from __future__ import annotations

import json
import os
import re

from . import cache, verify

SUMMARY_SYSTEM = (
    "TASK=summaries. You are a careful research assistant. For each paper you get only the title and abstract. "
    "Write concise, factual summaries using ONLY information in the abstract; never invent numbers, datasets or "
    "claims. If the abstract does not say something, omit that field. Reply with JSON only, shaped as "
    '{"papers":[{"id":"...","tldr":"<=30 words","problem":"1 sentence","method":"1 sentence",'
    '"results":"1 sentence with concrete numbers if given","why":"1 sentence on why it matters",'
    '"benchmarks":["dataset names stated in the abstract"]}]}'
)
SYNTH_SYSTEM = (
    "TASK=synthesis. You compare papers on one topic using only the short summaries provided. Each paper is "
    "numbered [#n]. Reply with JSON only: "
    '{"consensus":["..."],"tensions":["..."],"gaps":["..."]} with at most 4 short items per list. '
    "Cite supporting papers like [#2, #5]. Only state a tension if two papers genuinely disagree or trade off; "
    "an empty list is fine. Do not invent facts."
)


def enabled() -> bool:
    return bool(os.environ.get("RC_LLM_URL") and os.environ.get("RC_LLM_MODEL"))


def chat_json(system: str, user: str, timeout: float = 90) -> dict:
    import urllib.request

    url = os.environ["RC_LLM_URL"].rstrip("/") + "/chat/completions"
    headers = {"Content-Type": "application/json"}
    if os.environ.get("RC_LLM_KEY"):
        headers["Authorization"] = "Bearer " + os.environ["RC_LLM_KEY"]
    body = {
        "model": os.environ["RC_LLM_MODEL"],
        "temperature": 0.2,
        "messages": [{"role": "system", "content": system}, {"role": "user", "content": user}],
    }
    if os.environ.get("RC_LLM_JSON_MODE") == "1":
        body["response_format"] = {"type": "json_object"}
    req = urllib.request.Request(url, json.dumps(body).encode(), headers)
    with urllib.request.urlopen(req, timeout=timeout) as r:
        content = json.load(r)["choices"][0]["message"]["content"]
    return extract_json(content)


def chat_tools(messages: list[dict], tools: list[dict], timeout: float = 120) -> dict:
    """One tool-calling turn on an OpenAI-compatible endpoint. Returns the assistant message
    ({"role","content","tool_calls"?}). The model must support function calling."""
    import urllib.request

    url = os.environ["RC_LLM_URL"].rstrip("/") + "/chat/completions"
    headers = {"Content-Type": "application/json"}
    if os.environ.get("RC_LLM_KEY"):
        headers["Authorization"] = "Bearer " + os.environ["RC_LLM_KEY"]
    body = {"model": os.environ["RC_LLM_MODEL"], "temperature": 0.2, "messages": messages, "tools": tools}
    req = urllib.request.Request(url, json.dumps(body).encode(), headers)
    with urllib.request.urlopen(req, timeout=timeout) as r:
        return json.load(r)["choices"][0]["message"]


def extract_json(text: str) -> dict:
    text = re.sub(r"^```(?:json)?|```$", "", text.strip(), flags=re.M).strip()
    a, b = text.find("{"), text.rfind("}")
    if a < 0 or b < a:
        raise ValueError("model did not return JSON")
    return json.loads(text[a : b + 1])


def _s(v, limit=400):
    return v.strip()[:limit] if isinstance(v, str) and v.strip() else None


SUMMARY_VERSION = "sum-1"  # bump when SUMMARY_SYSTEM changes, so old text is not reused
SYNTH_VERSION = "syn-1"  # same for SYNTH_SYSTEM
LLM_TTL = 30 * 24 * 3600  # a month; the key carries the prompt version, model and abstract hash


def _model() -> str:
    return os.environ.get("RC_LLM_MODEL", "") or "model"


def _fp(text: str) -> str:
    import hashlib

    return hashlib.sha1(text.encode("utf-8", "replace")).hexdigest()[:10]


def _sum_key(pid: str, abstract: str) -> str:
    return f"llm:{SUMMARY_VERSION}:{_model()}:{pid}:{_fp(abstract)}"


def summarize_batch(batch: list[dict]) -> dict[str, dict]:
    """batch: [{id,title,abstract}] -> {id: summary}. Unknown ids and malformed fields are dropped.

    A summary is cached by paper id, model, prompt version and abstract hash, so a repeat search costs
    no tokens, and an edited abstract or a new prompt can never serve an old summary.
    """
    ids = {p["id"] for p in batch}
    out: dict[str, dict] = {}
    todo = []
    for p in batch:
        hit = cache.get(_sum_key(p["id"], p.get("abstract") or ""))
        if isinstance(hit, dict) and hit.get("tldr"):
            out[p["id"]] = hit
        else:
            todo.append(p)
    if not todo:
        return out
    data = chat_json(SUMMARY_SYSTEM, json.dumps({"papers": todo}))
    for item in data.get("papers", []):
        pid = str(item.get("id", ""))
        if pid not in ids:
            continue
        s = {k: _s(item.get(k)) for k in ("tldr", "problem", "method", "results", "why")}
        b = item.get("benchmarks")
        s["benchmarks"] = [x.strip()[:40] for x in b if isinstance(x, str)][:6] if isinstance(b, list) else []
        s = {k: v for k, v in s.items() if v}
        if s.get("tldr"):
            source = next((p["abstract"] for p in batch if p["id"] == pid), "")
            text = " ".join(str(s.get(k, "")) for k in ("tldr", "problem", "method", "results", "why"))
            bad = verify.unsupported(text, source)
            if bad:
                s["unverified"] = bad[:6]
            s["mode"] = "llm"
            out[pid] = s
            cache.put(_sum_key(pid, source), s, LLM_TTL)
    return out


def synthesize(items: list[dict]) -> dict:
    """items: [{n,title,tldr,theme}] -> {consensus,tensions,gaps}. Cached for the same inputs + model."""
    key = f"llm:{SYNTH_VERSION}:{_model()}:{_fp(json.dumps(items, sort_keys=True))}"
    hit = cache.get(key, LLM_TTL)
    if isinstance(hit, dict) and all(isinstance(hit.get(k), list) for k in ("consensus", "tensions", "gaps")):
        return {"consensus": hit["consensus"], "tensions": hit["tensions"], "gaps": hit["gaps"]}
    data = chat_json(SYNTH_SYSTEM, json.dumps({"papers": items}))
    out = {
        k: [x.strip()[:300] for x in data.get(k, []) if isinstance(x, str) and x.strip()][:4]
        for k in ("consensus", "tensions", "gaps")
    }
    cache.put(key, out, LLM_TTL)
    return out
