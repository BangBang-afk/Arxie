"""The research agent: an LLM that decides which tools to call, in what order, until it can write the brief.

Unlike the quick pipeline (fixed steps, no LLM needed), here the MODEL drives. It reads the topic, plans its own
searches (synonyms, sub-topics, method names), looks at what came back, ranks, summarises the papers it cares about,
and finally submits a report with consensus / tensions / gaps and a reading order.

Tools (all thin wrappers over the existing modules):
    search_arxiv       -> arxiv.search            adds papers to the agent's working set
    read_abstracts     -> full abstracts for chosen ids
    rank_and_map       -> pipeline.analyze        rank + cluster + 2-D map of the working set
    summarize_papers   -> llm.summarize_batch     structured summaries for chosen ids (parallel batches)
    submit_report      -> ends the run

Events yielded (SSE): step, papers, summaries, synthesis, warning, done   (documented in README.md)
Requires a model with tool/function calling. Safety rails: step budget, search budget, truncated tool output,
tool errors are fed back to the model so it can recover, and a deterministic fallback so the UI is never blank.
"""
from __future__ import annotations

import json
import os
import re
import threading
import time

from . import arxiv, embed, fulltext, llm, pipeline, scholar, summarize, verify
from .text import clip

MAX_SEARCHES = 5
MAX_FULLTEXT = 3  # papers whose full text we may read per run
MAX_GRAPH = 4  # citation / reference lookups per run
_trace_lock = threading.Lock()

SYSTEM = """You are a research agent that helps an ML student get oriented in a topic fast.
Goal: find the most relevant recent papers on the user's topic and produce a short reading brief.

Work in steps, calling tools:
1. search_arxiv 2-4 times with DIFFERENT queries: rephrase, use sub-topics, key method names, related terms.
   Do not just repeat the user's words. Aim for 20+ distinct candidate papers.
2. rank_and_map once you have enough candidates. It ranks them and groups them into themes.
3. summarize_papers for the top papers you will recommend (at most 10, in one or two calls).
4. Go deeper only where it matters: read_full_text for up to 3 papers whose abstract is not enough (the
   introduction and results sections), get_citations and get_references to follow the citation graph (at most 4
   lookups), and compare_papers or find_benchmarks to compare 2-6 ranked papers. This is extra evidence,
   not a replacement for ranking.
5. submit_report to finish: an overview, what the papers agree on (consensus), where they disagree or trade off
   (tensions), what is missing (gaps), and a reading_order of paper ids (foundational first). Before you
   submit, re-read your report against the summaries and drop any claim or number you cannot support.

Rules: you only know what the tools return: abstracts, plus the introduction and results of papers you read with
read_full_text. Never invent papers, numbers or claims. For fast-moving topics, pass since_months to search_arxiv
(e.g. 12) to prefer recent work. Cite papers by id. If a tool returns an error, adapt (different query, fewer ids).
Be efficient: stop as soon as you can write a good report. You have at most {steps} tool-using steps."""

TOOLS = [
    {
        "type": "function",
        "function": {
            "name": "search_arxiv",
            "description": "Search arXiv and add the results to your working set. Returns the new papers found.",
            "parameters": {
                "type": "object",
                "properties": {
                    "query": {"type": "string", "description": "Keywords or a short phrase, 2-8 words."},
                    "max_results": {"type": "integer", "description": "5-40, default 20"},
                    "categories": {"type": "string", "description": "Optional, e.g. 'cs.LG,cs.CL'"},
                    "since_months": {
                        "type": "integer",
                        "description": "Optional recency window in months, 1-120 (e.g. 12 = last year).",
                    },
                },
                "required": ["query"],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "read_abstracts",
            "description": "Get the full abstracts of up to 5 papers in your working set.",
            "parameters": {
                "type": "object",
                "properties": {"ids": {"type": "array", "items": {"type": "string"}}},
                "required": ["ids"],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "rank_and_map",
            "description": "Rank everything collected so far by relevance to the topic, group into themes and build "
            "the reading map shown to the user. Returns the ranking with theme labels. Can be called again later.",
            "parameters": {
                "type": "object",
                "properties": {"top_n": {"type": "integer", "description": "How many papers to keep, 5-50"}},
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "summarize_papers",
            "description": "Write structured summaries (tldr, problem, method, results, why it matters) for up to "
            "10 ranked papers. They appear on the user's cards. Returns each tldr.",
            "parameters": {
                "type": "object",
                "properties": {"ids": {"type": "array", "items": {"type": "string"}}},
                "required": ["ids"],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "read_full_text",
            "description": "Read the introduction and results sections of up to 3 ranked papers from their "
            "arXiv HTML page. Use it only when an abstract is not enough (e.g. a results table). Live arXiv "
            "only; at most 3 papers per run.",
            "parameters": {
                "type": "object",
                "properties": {"ids": {"type": "array", "items": {"type": "string"}}},
                "required": ["ids"],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "get_citations",
            "description": "Papers that cite a ranked paper, via the Semantic Scholar citation graph. "
            "They are not in your working set; use the titles to plan one more search. At most 4 graph "
            "lookups per run.",
            "parameters": {
                "type": "object",
                "properties": {
                    "id": {"type": "string", "description": "a paper id from your ranking"},
                    "limit": {"type": "integer", "description": "5-20, default 10"},
                },
                "required": ["id"],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "get_references",
            "description": "Papers that a ranked paper references, via Semantic Scholar. They are not in "
            "your working set; at most 4 graph lookups per run.",
            "parameters": {
                "type": "object",
                "properties": {
                    "id": {"type": "string", "description": "a paper id from your ranking"},
                    "limit": {"type": "integer", "description": "5-20, default 10"},
                },
                "required": ["id"],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "compare_papers",
            "description": "Side-by-side comparison (problem, method, results, benchmarks, numbers) of 2-4 "
            "papers you already ranked. Uses their summaries; summarise them first for a model-written version.",
            "parameters": {
                "type": "object",
                "properties": {"ids": {"type": "array", "items": {"type": "string"}}},
                "required": ["ids"],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "find_benchmarks",
            "description": "Benchmark matrix from the abstracts: which datasets 2-6 ranked papers evaluate "
            "on, the datasets they share, and their headline numbers. Use it before writing the brief.",
            "parameters": {
                "type": "object",
                "properties": {"ids": {"type": "array", "items": {"type": "string"}}},
                "required": ["ids"],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "submit_report",
            "description": "Finish. Submit the final brief. Call this exactly once, last.",
            "parameters": {
                "type": "object",
                "properties": {
                    "overview": {"type": "string", "description": "2-4 sentences on the state of the topic"},
                    "consensus": {"type": "array", "items": {"type": "string"}},
                    "tensions": {"type": "array", "items": {"type": "string"}},
                    "gaps": {"type": "array", "items": {"type": "string"}},
                    "reading_order": {"type": "array", "items": {"type": "string"}, "description": "paper ids"},
                },
                "required": ["overview", "reading_order"],
            },
        },
    },
]


class State:
    def __init__(self, topic: str, n: int, cats: str, since: int = 0):
        self.topic, self.n, self.cats = topic, n, cats
        self.since = max(0, min(120, int(since or 0)))
        self.papers: dict[str, dict] = {}
        self.source = "arxiv"
        self.searches = 0
        self.payload: dict | None = None
        self.summaries: dict[str, dict] = {}
        self.report: dict | None = None
        self.fulltext = 0
        self.graph = 0


def _strs(v, limit=4, size=300) -> list[str]:
    return [x.strip()[:size] for x in v if isinstance(x, str) and x.strip()][:limit] if isinstance(v, list) else []


def _tool(st: State, name: str, a: dict) -> tuple[dict, list[tuple[str, dict]]]:
    """Run one tool. Returns (result for the model, events for the UI). Raises ValueError for bad usage."""
    if name == "search_arxiv":
        if st.searches >= MAX_SEARCHES:
            raise ValueError(f"Search budget used up ({MAX_SEARCHES}). Call rank_and_map now.")
        q = " ".join(str(a.get("query", "")).split())[:200]
        if len(q) < 2:
            raise ValueError("query is required")
        k = min(40, max(5, int(a.get("max_results") or 20)))
        raw_since = a.get("since_months")
        if isinstance(raw_since, (int, float)) and not isinstance(raw_since, bool) and raw_since > 0:
            st.since = min(120, int(raw_since))
        found, st.source = arxiv.search(q, k, str(a.get("categories") or ""), False, st.since)
        st.searches += 1
        if not st.topic:
            st.topic = q  # MCP and other stateless callers set the topic with the first search
        new = [p for p in found[:k] if p["id"] not in st.papers]
        for p in new:
            st.papers[p["id"]] = p
        return {
            "added": len(new),
            "working_set": len(st.papers),
            "new_papers": [
                {"id": p["id"], "title": p["title"], "year": p["published"][:4], "snippet": clip(p["abstract"], 140)}
                for p in new[:12]
            ],
        }, [("progress", {"msg": f"search {st.searches}/{MAX_SEARCHES} · {len(st.papers)} candidates"})]

    if name == "read_abstracts":
        ids = [i for i in a.get("ids", []) if isinstance(i, str)][:5]
        missing = [i for i in ids if i not in st.papers]
        if missing:
            raise ValueError(f"unknown ids {missing}; use ids returned by search_arxiv")
        return {"papers": [{"id": i, "title": st.papers[i]["title"], "abstract": clip(st.papers[i]["abstract"], 1400)} for i in ids]}, []

    if name == "rank_and_map":
        if not st.papers:
            raise ValueError("working set is empty; call search_arxiv first")
        top_n = min(50, max(5, int(a.get("top_n") or st.n)))
        cand = list(st.papers.values())
        emb = None
        if embed.enabled():
            try:
                emb = embed.scores(st.topic, cand)
            except Exception:  # noqa: BLE001 - degrade to lexical
                emb = None
        influence = None
        if scholar.enrich_enabled() and st.source != "demo":
            try:
                scholar.enrich(cand)
                influence = {p["id"]: p.get("citations", 0) for p in cand}
            except Exception:  # noqa: BLE001 - citation data is optional
                influence = None
        payload, _ = pipeline.analyze(st.topic, cand, top_n, st.source, emb, influence=influence)
        payload["agent"] = True
        for p in payload["papers"]:  # keep earlier LLM summaries if we re-rank
            if p["id"] in st.summaries:
                p["summary"] = st.summaries[p["id"]]
        st.payload = payload
        theme = {c["id"]: c["label"] for c in payload["clusters"]}
        return {
            "themes": [{"id": c["id"], "label": c["label"], "size": c["size"]} for c in payload["clusters"]],
            "ranking": [
                {"rank": i, "id": p["id"], "title": p["title"], "score": p["score"], "theme": theme[p["cluster"]]}
                for i, p in enumerate(payload["papers"], 1)
            ],
        }, [("papers", payload)]

    if name == "summarize_papers":
        if st.payload is None:
            raise ValueError("call rank_and_map first")
        ids = [i for i in a.get("ids", []) if isinstance(i, str)][:10]
        missing = [i for i in ids if i not in st.papers]
        if missing or not ids:
            raise ValueError(f"unknown or empty ids {missing}")
        batches = [
            [{"id": i, "title": st.papers[i]["title"], "abstract": clip(st.papers[i]["abstract"], 1800)} for i in ids[j : j + 5]]
            for j in range(0, len(ids), 5)
        ]
        from concurrent.futures import ThreadPoolExecutor

        with ThreadPoolExecutor(max_workers=max(1, int(os.environ.get("RC_LLM_WORKERS", "4")))) as ex:
            got: dict[str, dict] = {}
            for part in ex.map(llm.summarize_batch, batches):
                got.update(part)
        st.summaries.update(got)
        return {"summaries": [{"id": i, "tldr": s.get("tldr", "")} for i, s in got.items()]}, ([("summaries", got)] if got else [])

    if name == "read_full_text":
        if st.payload is None:
            raise ValueError("call rank_and_map first")
        ids = list(dict.fromkeys(i for i in a.get("ids", []) if isinstance(i, str)))[:MAX_FULLTEXT]
        if not ids:
            raise ValueError("ids is required")
        if st.fulltext + len(ids) > MAX_FULLTEXT:
            raise ValueError(f"full-text budget is {MAX_FULLTEXT} papers per run")
        shown = {p["id"] for p in st.payload["papers"]}
        unknown = [i for i in ids if i not in shown]
        if unknown:
            raise ValueError(f"unknown ids {unknown}; use your ranked papers")
        docs = []
        for i in ids:
            doc = fulltext.get(i)
            st.fulltext += 1
            docs.append({"id": i, "title": st.papers[i]["title"], "intro": doc["intro"],
                         "results": doc["results"], "sections": doc["sections"]})
        return {"full_text": docs}, []

    if name in ("get_citations", "get_references"):
        if st.payload is None:
            raise ValueError("call rank_and_map first")
        pid = str(a.get("id") or "")
        if pid not in {p["id"] for p in st.payload["papers"]}:
            raise ValueError("id must be one of your ranked papers")
        if st.graph >= MAX_GRAPH:
            raise ValueError(f"citation-graph budget used up ({MAX_GRAPH} lookups)")
        kind = "citations" if name == "get_citations" else "references"
        papers = scholar.graph(pid, kind, min(20, max(5, int(a.get("limit") or 10))))
        st.graph += 1
        return {"papers": papers, "note": "not in your working set; search_arxiv to add them"}, []

    if name == "compare_papers":
        if st.payload is None:
            raise ValueError("call rank_and_map first")
        ids = list(dict.fromkeys(i for i in a.get("ids", []) if isinstance(i, str)))
        if not 2 <= len(ids) <= 4:
            raise ValueError("give 2-4 paper ids")
        shown = {p["id"]: p for p in st.payload["papers"]}
        unknown = [i for i in ids if i not in shown]
        if unknown:
            raise ValueError(f"unknown ids {unknown}; use your ranked papers")
        rows = []
        for i in ids:
            p = shown[i]
            s = st.summaries.get(i) or p["summary"]
            rows.append({
                "id": i,
                "title": p["title"],
                "problem": s.get("problem") or "",
                "method": s.get("method") or "",
                "results": s.get("results") or "",
                "benchmarks": s.get("benchmarks") or [],
                "highlights": s.get("highlights") or [],
            })
        return {"comparison": rows}, []

    if name == "find_benchmarks":
        if st.payload is None:
            raise ValueError("call rank_and_map first")
        ids = list(dict.fromkeys(i for i in a.get("ids", []) if isinstance(i, str)))
        if not 2 <= len(ids) <= 6:
            raise ValueError("give 2-6 paper ids")
        shown = {p["id"] for p in st.payload["papers"]}
        unknown = [i for i in ids if i not in shown]
        if unknown:
            raise ValueError(f"unknown ids {unknown}; use your ranked papers")
        by_paper, matrix = [], {}
        for i in ids:
            abstract = st.papers[i]["abstract"]
            names = summarize.benchmarks(abstract)
            by_paper.append({"id": i, "title": st.papers[i]["title"], "benchmarks": names,
                              "numbers": summarize.highlights(abstract)})
            for b in names:
                matrix.setdefault(b, []).append(i)
        shared = [
            {"dataset": b, "papers": ps}
            for b, ps in sorted(matrix.items(), key=lambda kv: (-len(kv[1]), kv[0]))
            if len(ps) >= 2
        ]
        return {"shared": shared[:8], "by_paper": by_paper}, []

    if name == "submit_report":
        order = [i for i in _strs(a.get("reading_order"), 50, 40) if i in st.papers]
        st.report = {
            "overview": str(a.get("overview", ""))[:800],
            "consensus": _strs(a.get("consensus")),
            "tensions": _strs(a.get("tensions")),
            "gaps": _strs(a.get("gaps")),
            "reading_order": order,
        }
        # Abstract-only honesty check: every significant number must exist in a ranked paper's abstract.
        shown = {p["id"] for p in (st.payload or {}).get("papers", [])}
        sources = [p["abstract"] for pid, p in st.papers.items() if pid in shown] or [p["abstract"] for p in st.papers.values()]
        text = " ".join([st.report["overview"], *st.report["consensus"], *st.report["tensions"], *st.report["gaps"]])
        bad = verify.unsupported(text, "\n".join(sources))
        if bad:
            st.report["unverified_numbers"] = bad[:6]
        events = [("synthesis", st.report)]
        if bad:
            events.append(("warning", {"msg": f"Brief mentions numbers not found in the abstracts: {', '.join(bad[:4])}"}))
        return {"ok": True, "unverified_numbers": bad[:6]}, events

    raise ValueError(
        f"unknown tool '{name}'. Available: search_arxiv, read_abstracts, rank_and_map, summarize_papers, "
        "read_full_text, get_citations, get_references, compare_papers, find_benchmarks, submit_report"
    )


def _brief_args(a: dict) -> dict:
    return {k: (v if not isinstance(v, (list, str)) or len(str(v)) < 90 else str(v)[:90] + "…") for k, v in a.items()}


def _clip_obj(v, size: int = 2000):
    """Truncate a JSON-ish value so a trace file stays small and safe to read."""
    if isinstance(v, str):
        return clip(v, size)
    if isinstance(v, list):
        return [_clip_obj(x, size) for x in v[:20]]
    if isinstance(v, dict):
        return {str(k): _clip_obj(x, size) for k, x in list(v.items())[:20]}
    return v


def _trace(rec: dict) -> None:
    """Append one line to the agent trace when RC_VERBOSE=1. Best effort: never break a run."""
    if os.environ.get("RC_VERBOSE") != "1":
        return
    path = os.environ.get("RC_TRACE") or os.path.join(
        os.path.dirname(os.path.dirname(os.path.abspath(__file__))), ".cache", "agent-trace.jsonl"
    )
    try:
        os.makedirs(os.path.dirname(path), exist_ok=True)
        line = json.dumps({"ts": round(time.time(), 3), **_clip_obj(rec, 2000)}, ensure_ascii=False)
        with _trace_lock, open(path, "a", encoding="utf-8") as f:
            f.write(line + "\n")
    except OSError:
        pass


def _normalize_call(obj) -> list[dict]:
    """Turn one model-proposed object into OpenAI-shaped tool calls, or []."""
    if isinstance(obj, list):
        return [c for x in obj for c in _normalize_call(x)]
    if not isinstance(obj, dict):
        return []
    if isinstance(obj.get("tool_calls"), list):
        return [c for x in obj["tool_calls"] for c in _normalize_call(x)]
    fn = obj.get("function") if isinstance(obj.get("function"), dict) else None
    if fn is not None:
        name = fn.get("name") or obj.get("name")
        args = fn.get("arguments", obj.get("arguments"))
    else:
        name = obj.get("name") or obj.get("tool")
        args = obj.get("arguments", obj.get("parameters", obj.get("args")))
    if not isinstance(name, str) or not name.strip():
        return []
    if isinstance(args, str):
        try:
            args = json.loads(args)
        except ValueError:
            args = {}
    if not isinstance(args, dict):
        args = {}
    return [{"id": f"call_content_{len(name)}", "type": "function",
             "function": {"name": name, "arguments": json.dumps(args)}}]


def _tool_calls_from_content(text: str) -> list[dict]:
    """Some models put the call in `content` instead of `tool_calls` (common with local models).

    Accepts a bare object, a list, an OpenAI-style {"tool_calls": [...]} wrapper, or fenced JSON.
    Returns [] for ordinary prose so a final answer is never mistaken for a tool call.
    """
    if not text or not isinstance(text, str):
        return []
    raw = re.sub(r"^```(?:json)?|```$", "", text.strip(), flags=re.M).strip()
    candidates = []
    for chunk in (raw, raw[raw.find("{") : raw.rfind("}") + 1]):
        if not chunk:
            continue
        try:
            obj = json.loads(chunk)
        except ValueError:
            continue
        calls = _normalize_call(obj)
        if calls:
            candidates.extend(calls)
            break
    seen, out = set(), []
    for c in candidates:
        key = (c["function"]["name"], c["function"]["arguments"])
        if key not in seen:
            seen.add(key)
            out.append(c)
    for i, c in enumerate(out):
        c["id"] = f"call_content_{i}"
    return out


def run(q: str, n: int = 15, cats: str = "", since: int = 0):
    t0 = time.time()
    max_steps = max(3, int(os.environ.get("RC_AGENT_STEPS", "8")))
    st = State(q, n, cats, since)
    msgs = [{"role": "system", "content": SYSTEM.format(steps=max_steps)}, {"role": "user", "content": f"Topic: {q}\nKeep the top {n} papers."}]
    nudges = 0
    failed: Exception | None = None

    for step in range(1, max_steps + 1):
        try:
            _trace({"kind": "request", "topic": q, "turn": step, "messages": msgs})
            msg = llm.chat_tools(msgs, TOOLS)
        except Exception as e:  # noqa: BLE001
            failed = e
            _trace({"kind": "error", "topic": q, "turn": step, "error": str(e)[:300]})
            break
        calls = msg.get("tool_calls") or []
        if not calls:  # local models often put the call in content; recover it instead of giving up
            recovered = _tool_calls_from_content(msg.get("content") or "")
            if recovered:
                calls = recovered
                msg = {**msg, "content": "", "tool_calls": calls}
        _trace({"kind": "response", "topic": q, "turn": step, "content": msg.get("content") or "",
                "tool_calls": calls})
        msgs.append({"role": "assistant", "content": msg.get("content") or "", **({"tool_calls": calls} if calls else {})})
        if msg.get("content") and calls:
            yield "step", {"id": f"{step}t", "step": step, "tool": "think", "status": "ok", "note": clip(msg["content"], 240)}
        if not calls:
            if st.report or nudges >= 2:
                break
            nudges += 1
            msgs.append({"role": "user", "content": "Use the tools to continue, and finish by calling submit_report."})
            continue
        for c in calls:
            cid = c.get("id") or f"call_{step}"
            name = (c.get("function") or {}).get("name", "")
            try:
                args = json.loads((c.get("function") or {}).get("arguments") or "{}")
                if not isinstance(args, dict):
                    raise ValueError("arguments must be a JSON object")
            except (ValueError, TypeError):
                args = {}
            yield "step", {"id": cid, "step": step, "tool": name, "args": _brief_args(args), "status": "running"}
            try:
                result, events = _tool(st, name, args)
                note = _note(name, result)
                status = "ok"
            except (ValueError, TypeError, arxiv.ArxivError, fulltext.FullTextError, scholar.ScholarError) as e:
                result, events, note, status = {"error": str(e)}, [], str(e)[:160], "error"
            except Exception as e:  # noqa: BLE001 - e.g. LLM batch failure inside summarize_papers
                result, events, note, status = {"error": f"tool failed: {str(e)[:160]}"}, [], f"failed: {str(e)[:120]}", "error"
            yield from events
            _trace({"kind": "tool", "topic": q, "turn": step, "name": name, "args": args,
                    "status": status, "result": result})
            yield "step", {"id": cid, "step": step, "tool": name, "status": status, "note": note}
            msgs.append({"role": "tool", "tool_call_id": cid, "content": json.dumps(result)[:7000]})
            if st.report:
                break
        if st.report:
            break

    # never leave the user with a blank page
    if failed is not None:
        yield "warning", {"msg": f"Agent stopped: {' '.join(str(failed).split())[:140]}. Is the model tool-calling capable?"}
    elif st.report is None:
        yield "warning", {"msg": "Agent hit its step limit before writing the report; showing what it gathered."}
    if st.payload is None:
        if st.papers:
            payload, _ = pipeline.analyze(q, list(st.papers.values()), n, st.source)
            yield "papers", payload
        else:
            yield from pipeline.run(q, n, cats, since_months=since)
            return
    yield "done", {"took_ms": int((time.time() - t0) * 1000), "steps": st.searches}


def _note(name: str, r: dict) -> str:
    if name == "search_arxiv":
        return f"+{r['added']} new papers ({r['working_set']} in working set)"
    if name == "read_abstracts":
        return f"read {len(r['papers'])} abstracts"
    if name == "rank_and_map":
        return f"ranked {len(r['ranking'])} papers into {len(r['themes'])} themes"
    if name == "summarize_papers":
        return f"summarised {len(r['summaries'])} papers"
    if name == "read_full_text":
        return f"read introduction + results of {len(r['full_text'])} papers"
    if name in ("get_citations", "get_references"):
        return f"{len(r['papers'])} {name[4:]} papers"
    if name == "compare_papers":
        return f"compared {len(r['comparison'])} papers"
    if name == "find_benchmarks":
        return f"{len(r['shared'])} shared benchmarks"
    return "report submitted"
