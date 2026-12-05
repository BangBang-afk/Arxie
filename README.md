# Arxie

Arxie is a local **AI research agent** for arXiv. Type a topic and get papers ranked by relevance, clustered into
themes on a reading map, with structured summaries and a cross-paper brief. The model (optional) plans
its own searches with tools; without a model the same pipeline runs instantly in **quick mode**.

Zero runtime dependencies: Python 3.10+ standard library only. The frontend is one `static/index.html`,
no CDN, no build step.

![Desktop, light theme](docs/screenshot-desktop.png)

## Quickstart

```bash
cd research-copilot
python server.py            # live arXiv, no LLM
# open http://127.0.0.1:8765
```

Offline demo (synthetic `[Demo]` papers, no network):

```bash
RC_OFFLINE=1 python server.py
```

Windows PowerShell:

```powershell
$env:RC_OFFLINE="1"; python server.py
```

No `pip install` is required. Every dependency is in the Python standard library.

## What you get

- **Live arXiv search** with an AND query first and an OR fallback when results are too few.
  Requests are serialised and spaced **≥ 3 s** apart, with a descriptive User-Agent and a 24 h SQLite cache
  that drops entries older than 14 days and keeps at most 2000 rows.
- **Hybrid ranking** — BM25 + TF-IDF cosine + phrase bonus; title weighted double; optional embeddings.
- **Relevance floor** — zero-score papers are dropped when enough real matches exist. If they are needed
  to fill the requested count, they are shown with a `weak match` badge instead of silently padding.
- **Theme clusters and labels** derived from titles, with generic words rejected. The reading map is
  MDS-laid-out, DPR-aware, hoverable, and legend chips filter both the map and the list.
- **Instant summaries** (TL;DR, problem, method, results, why it matters, benchmarks, numbers) computed
  from the abstract with no model. When an LLM is configured its summaries stream in and replace them.
- **Agent trace** — when a tool-calling model is configured, the UI shows each step: queries planned,
  papers ranked, summaries batched, report submitted.
- **Exports** — Markdown brief and BibTeX for the reading list; stars persist in `localStorage`.

| Desktop dark | Mobile (390 px) |
|---|---|
| ![Desktop, dark theme](docs/screenshot-dark.png) | ![Mobile](docs/screenshot-mobile.png) |

## Agent mode

The agent is optional. Set an OpenAI-compatible endpoint whose model supports tool calling:

```bash
RC_LLM_URL=http://localhost:11434/v1 RC_LLM_MODEL=llama3.1 python server.py
```

Tools are read-only (`search_arxiv`, `read_abstracts`, `rank_and_map`, `summarize_papers`,
`read_full_text`, `get_citations`, `get_references`, `compare_papers`, `find_benchmarks`,
`submit_report`). Step, search, full-text and citation-graph budgets are enforced, tool errors are fed
back to the model, and any failure falls back to quick mode with a `warning` event — never a blank
page. See `.env.example` for OpenAI, OpenRouter, LM Studio and vLLM examples.

Go deeper than the video: `read_full_text` opens the publisher's HTML for up to 3 papers and keeps the
introduction and results sections (so results tables are finally visible); `get_citations` and
`get_references` follow the Semantic Scholar citation graph one step out; `compare_papers` and
`find_benchmarks` build a problem/method/results and a dataset × paper table from the ranked papers.
All are bounded and read-only.

Prefer the terminal? `python -m rc "retrieval-augmented generation" -n 15 --md` prints the same brief
as Markdown from quick mode (no model needed; add `--offline` for the demo papers). `python -m rc.mcp`
exposes the same tools over the Model Context Protocol (stdio) for opencode, Claude Desktop and other
MCP clients.

Reliability and honesty checks that run without a real model:

- **Content tool calls** — some local models put the call JSON in `content` instead of `tool_calls`; the
  agent recovers bare objects, arrays, fenced JSON and `tool`/`parameters` synonyms.
- **Replayable trace** — `RC_VERBOSE=1` writes every request, response and tool result (truncated) to
  `.cache/agent-trace.jsonl`, so a failed run can be inspected offline.
- **Number verification** — percentages, decimals and integers ≥ 10 written by the model are checked
  against the source abstracts. Unsupported numbers are flagged on the card (`⚠ Not in the abstract`) and
  in the report warning instead of being presented as fact.
- **Scripted mock model** — the full agent loop is covered offline in `tests/test_agent.py`.

> Tuning against three **real** models (Ollama, a small hosted model, a strong one) has **not** been
> executed here: this environment has no tool-calling model or key. The agent's behaviour with real
> models, and the embedding quality on a hard query, remain unvalidated.

## Configuration

Real environment variables win over `.env`.

| Variable | Default | Meaning |
|---|---|---|
| `RC_PORT` | `8765` | HTTP port |
| `RC_HOST` | `127.0.0.1` | Bind address. `0.0.0.0` exposes an app **without authentication** |
| `RC_OFFLINE` | unset | `1` = synthetic `[Demo]` papers, no network |
| `RC_CACHE` | `.cache/rc-cache.sqlite` | SQLite response cache (24 h TTL) |
| `RC_ARXIV_URL` | `https://export.arxiv.org/api/query` | arXiv endpoint override |
| `RC_VERBOSE` | unset | `1` = request log + agent trace |
| `RC_TRACE` | `.cache/agent-trace.jsonl` | Agent trace path (used when `RC_VERBOSE=1`) |
| `RC_LLM_URL` | unset | OpenAI-compatible base URL; enables the agent |
| `RC_LLM_MODEL` | unset | Tool-calling model name |
| `RC_LLM_KEY` | unset | Bearer token for the LLM endpoint |
| `RC_LLM_WORKERS` | `4` | Parallel summary batches |
| `RC_LLM_JSON_MODE` | unset | `1` = request `response_format=json_object` |
| `RC_AGENT_STEPS` | `8` | Hard cap on agent turns |
| `RC_EMBED_URL` | unset | OpenAI-compatible embeddings base URL |
| `RC_EMBED_MODEL` | unset | Embedding model; enables semantic re-ranking |
| `RC_EMBED_KEY` | unset | Bearer token for embeddings |
| `RC_S2_URL` | `https://api.semanticscholar.org/graph/v1` | Citation graph endpoint override |
| `RC_S2_KEY` | unset | Semantic Scholar API key (higher rate limit; public works without one) |

## API

`GET /api/search?q=<topic>&n=<5..50>&cats=<cs.LG,cs.CL>&mode=auto|agent|quick` returns Server-Sent Events:

| Event | Payload |
|---|---|
| `papers` | ranked papers, clusters, map coordinates, instant summaries |
| `summaries` | `{paper_id: summary}` batches as an LLM finishes |
| `synthesis` | `{consensus, tensions, gaps}` |
| `step` | agent step (only in agent mode) |
| `warning` | non-fatal degradation (LLM/embeddings down, parsing issue) |
| `error` | fatal search error, e.g. arXiv unreachable |
| `done` | `{took_ms}` |

Also: `GET /healthz`, `GET /api/config`, `GET /` (the app).

## Verify

```bash
python -m unittest discover -s tests -v   # 63 offline tests, no network, ~5 s
python tools/bench.py                     # cold start, latency p50/p95, page weight
python tools/eval_clusters.py             # clustering purity on the synthetic demo
python tools/smoke_live.py                # live arXiv: 5 topics, politeness, cache
```

Measured on 2026-12-05 (Windows, Python 3.12):

| Check | Result |
|---|---|
| Offline pipeline, n=15, p50 / p95 | **28.3 ms / 42.6 ms** (limit 50 ms) |
| Cold start (`import server`, best of 5) | **95 ms** (limit 200 ms) |
| Page weight | **49.4 KB** (limit 60 KB) |
| Demo clustering purity | **0.846** with all 13 papers, **0.800** at n=10 (target ≥ 0.8) |
| Live smoke: 5 topics × 10 papers | 30 candidates each, request gaps **3.00 s**, cached repeat **0.8–1.9 ms** |
| Tests | **68 passed** in ~5.5 s |

## Architecture

```
browser  static/index.html (vanilla JS, <canvas> map, EventSource)
   │  GET /api/search → SSE
server.py  http.server ThreadingHTTPServer built in make_server(); import stays light
   ├─ rc/agent.py      tool-calling loop, budgets, fallback (optional LLM)
   ├─ rc/pipeline.py   quick mode + analyze(): rank → relevance floor → cluster → instant summaries
   ├─ rc/arxiv.py      query builder, Atom parser, 3 s politeness, SQLite cache, offline fixture
   ├─ rc/rank.py       BM25 + TF-IDF cosine + phrase bonus (+ optional embeddings)
   ├─ rc/cluster.py    spherical k-means, title-based labels, classical-MDS 2-D layout
   ├─ rc/summarize.py  heuristic sections, benchmarks, numbers
   ├─ rc/verify.py     numbers written by the model that are absent from the abstract
   ├─ rc/fulltext.py   optional full text: arXiv HTML intro + results (live, 3 s gap, 24 h cache)
   ├─ rc/scholar.py    optional citation graph via Semantic Scholar (3 s gap, 24 h cache)
   ├─ rc/__main__.py   python -m rc: Markdown brief from quick mode
   ├─ rc/mcp.py        python -m rc.mcp: the agent tools over MCP (stdio)
   └─ rc/llm.py        OpenAI-compatible chat/JSON/tool client
```

## Docker

```bash
docker build -t arxie .
docker run --rm -p 8765:8765 arxie
```

Uses `python:3.13-slim`, installs nothing, and runs as a single `python server.py` process.

## Optional editable install

```bash
pip install -e .        # downloads setuptools once if it is missing; runtime stays dependency-free
arxie
```

The console script expects the repository layout (it serves `static/index.html` and `fixtures/`), so use
it from a checkout. Running `python server.py` never requires an install.

## Limitations

- **Abstracts only by default.** Instant summaries and the brief cannot see methods or results beyond the
  abstract; every paper card says so. Agent mode can `read_full_text` (introduction and results only,
  live arXiv) to go one step deeper, but quick mode stays abstract-only.
- **Citation graph is one hop.** `get_citations` / `get_references` ask Semantic Scholar once per paper
  (no key needed, 3 s apart); there is no multi-hop graph, and papers without an arXiv id link to
  Semantic Scholar instead.
- **Demo data is synthetic.** `RC_OFFLINE=1` uses hand-written `[Demo]` papers with ids `9999.*`; they are
  labelled in the UI and are not real literature.
- **No auth, no DB, no accounts.** Progress lives in memory / `localStorage`; the cache is a local SQLite file.
- The agent has only been validated against a scripted mock model so far; real-model behaviour varies.
  Its deterministic reliability checks (tool-call recovery, number verification, trace) are tested.
- Built for a single local user. Don't expose `RC_HOST=0.0.0.0` to an untrusted network.
