# Arxie — Build Plan

A local **AI research agent**. You type an ML topic and an LLM-driven agent decides what to do: it plans several
arXiv searches (synonyms, sub-topics, method names), reads what came back, ranks and clusters the papers, summarises
the ones worth reading, and submits a brief (consensus / tensions / gaps / reading order). The UI shows its steps
live and draws a clustered "reading map". It is a faster, lighter rebuild of the "AI Agent for ML Research" video.

Two modes share the same tools:
- **Agent mode** (needs a tool-calling LLM): the model chooses the tools and the order. This is the product.
- **Quick mode** (no LLM, no key): a fixed, instant pipeline with heuristic summaries. It is the fallback when the
  model fails or no key is set, and the fast path for demos and tests.

> **How to use this file in opencode:** open the project folder, run `opencode`, then say:
> *"Read PLAN.md and AGENTS.md. Do Phase 0, then Phase 1. Stop after each phase and show me the test output."*
> Each phase below ends with a ready-to-paste prompt and acceptance criteria.

---

## 1. What the reference video does (what we are matching)

From the frames: a Flask app on localhost with a search box. Pipeline status shows four steps:
**Query arXiv → Rank by relevance → Generate summaries → Map research landscape** ("usually takes 1–2 minutes for 5 papers").

| Feature seen in video | Notes |
|---|---|
| arXiv search via the `arxiv` Python package (`Paper` dataclass: title, authors, abstract, ids, urls, published, categories, relevance_score, summary) | |
| Semantic relevance ranking, "not just the best keyword matches" | embeddings vs. keyword |
| Per-paper card: title, authors, date, arXiv/PDF buttons, category chips, **TL;DR**, then **Problem / Method / Key results / Why it matters** | LLM-written |
| "Benchmarks extracted" table (paper, dataset, metric, result, baseline) | |
| "Method clusters" with short descriptions | |
| **Consensus** and **Tensions** panels ("No major disagreements detected") | cross-paper synthesis |
| **Reading map**: dark canvas, coloured nodes, edges, legend (Foundational RAG, Dense retrieval, Self-correcting RAG, Graph & hierarchical, Evaluation, Long context), "hover to push nodes" | |
| Caveat stated by the author: **uses abstracts only** | full text is the obvious next step |

## 2. How we beat it: faster, lighter, better

| | Reference (inferred) | Target here |
|---|---|---|
| **Wait time** | 1–2 min for 5 papers (sequential LLM calls) | **Useful results in < 1 s** (instant offline summaries), LLM upgrades stream in afterwards; repeat searches < 50 ms (SQLite cache) |
| **Dependencies** | Flask + `arxiv` + embedding/LLM SDKs | **Zero runtime dependencies** (Python stdlib only). Frontend is one HTML file, no CDN, no build step |
| **Weight** | Heavy install | < 150 KB of source, page < 60 KB, cold start < 200 ms |
| **Needs an API key?** | Yes | Agent mode needs any **tool-calling** model on an OpenAI-compatible endpoint (OpenAI, OpenRouter, Ollama with a tool-capable model, LM Studio, vLLM). Quick mode needs nothing |
| **Privacy / cost** | Cloud LLM per paper | Works fully local with Ollama. The agent only sends abstracts; tool output is truncated, so a run is ~6-9 short LLM turns, and summaries are batched 5 papers per call |
| **Agency** | Fixed 4-step pipeline | The model plans its own queries, re-ranks, and decides when it has enough; step and search budgets keep it bounded |
| **Progressive UI** | Spinner | Server-Sent Events: cards appear → summaries upgrade → synthesis appears |
| **Better than video** | abstracts only | Optional **deep mode** (full text intro/results), CLI, exports, reading list, compare view (see Phase 6) |

Hard targets (verify in Phase 7): offline search end-to-end < 50 ms; page weight < 60 KB; `pip install` not required.

## 3. Architecture

```
browser (static/index.html, vanilla JS, <canvas> map, live agent trace)
   │  EventSource GET /api/search?q=&n=&cats=&mode=auto|agent|quick
   ▼
server.py  (http.server built in make_server(), SSE)   import is light; mode auto = agent if an LLM is configured, else quick
   ├─ rc/agent.py     THE AGENT: tool-calling loop. Tools: search_arxiv · read_abstracts · rank_and_map ·
   │                  summarize_papers · read_full_text · get_citations · get_references · compare_papers ·
   │                  find_benchmarks · submit_report. Step/search/full-text/graph budgets, tool errors fed
   │                  back to the model, deterministic fallback so the UI is never blank.
   │                  Events: step · papers · summaries · synthesis
   └─ rc/pipeline.py  quick mode (fixed steps) + analyze() = rank+cluster+summaries, reused by the agent
   ├─ rc/arxiv.py     query build (AND, then OR fallback), Atom parse, 3 s politeness gap, 24 h cache, offline fixture
   ├─ rc/rank.py      BM25 + TF-IDF cosine + phrase bonus  (+ optional embeddings)  → score 0..1
   ├─ rc/embed.py     optional OpenAI-compatible /embeddings, vectors cached per paper
   ├─ rc/cluster.py   spherical k-means on TF-IDF, cluster labels, classical-MDS 2-D layout
   ├─ rc/summarize.py cue-based Problem/Method/Results/Why split + benchmark & number extraction (instant, offline)
   ├─ rc/llm.py       optional OpenAI-compatible chat: batch summaries (JSON) + synthesis
   ├─ rc/text.py      tokenizer, light stemmer, stopwords, clip()
   ├─ rc/verify.py    numbers written by the model that are absent from the abstract
   ├─ rc/fulltext.py  optional full text: arXiv HTML intro + results (live only, 3 s gap, 24 h cache)
   ├─ rc/scholar.py   optional citation graph via Semantic Scholar (3 s gap, 24 h cache)
   ├─ rc/__main__.py  python -m rc "topic": Markdown brief from quick mode
   ├─ rc/mcp.py       python -m rc.mcp: the agent tools over MCP (stdio)
   └─ rc/cache.py     SQLite key/value
fixtures/demo_atom.xml   13 SYNTHETIC papers (ids 9999.*, titles prefixed "[Demo]") — generated by tools/make_demo_fixture.py
```

**SSE contract** (`GET /api/search`, query params: `q` 2–200 chars, `n` 5–50 default 15, `cats` optional like `cs.LG,cs.CL`):

| event | payload |
|---|---|
| `papers` | `{query, source: arxiv\|cache\|demo, n_candidates, ranker, llm, took_ms, clusters:[{id,label,size}], papers:[{id,title,authors,n_authors,published,categories,primary,url,pdf,score,cluster,x,y,summary}]}` — papers already best-first; `x,y` in 0..1 |
| `summaries` | `{<arxiv_id>: {tldr, problem, method, results, why, benchmarks[], mode:"llm"}}` (repeats per batch) |
| `synthesis` | quick mode: `{consensus[], tensions[], gaps[]}`; agent mode also has `overview` and `reading_order[]` (paper ids, foundational first) |
| `step` | agent only: `{id, step, tool, args?, status: running\|ok\|error, note?}` — sent twice per tool call (running, then result); `tool:"think"` carries the model's short reasoning text |
| `warning` | `{msg}` non-fatal |
| `error` | `{msg}` fatal for this search |
| `done` | `{took_ms}` — client must close the EventSource here (otherwise it auto-reconnects) |

Other routes: `GET /` page · `GET /api/config` → `{llm, agent, embeddings, offline}` · `GET /healthz`.

**Environment variables** (also read from `.env`): `RC_PORT` (8765 — not 5000, macOS AirPlay uses it), `RC_HOST` (127.0.0.1),
`RC_OFFLINE=1`, `RC_CACHE` (sqlite path), `RC_AGENT_STEPS` (8), `RC_LLM_URL`, `RC_LLM_MODEL`, `RC_LLM_KEY`, `RC_LLM_WORKERS` (4), `RC_LLM_JSON_MODE=1`,
`RC_EMBED_URL`, `RC_EMBED_MODEL`, `RC_EMBED_KEY`, `RC_VERBOSE=1`.

## 4. Current state (honest status)

**All phases through 7 are implemented here**, plus Phase 6.1 and Phase 6.2:

- Phase 1: `static/index.html`, one file, no CDN, 49.4 KB.
- Phase 2: `tests/` (offline, no network).
- Phase 3: relevance floor, cluster labels, `tools/eval_clusters.py` (purity 0.846).
- Phase 4: live arXiv, politeness gap and cache; `tools/smoke_live.py` measured 5 topics.
- Phase 5 (partial): tool-call recovery from `content`, `RC_VERBOSE` trace, number verification.
  Running the agent against three **real** models has **not** been done: this environment has no
  tool-calling model or key. That remains the biggest open risk.
- Phase 6.1: `read_full_text`, `get_citations`, `get_references`, `compare_papers`,
  `find_benchmarks`, plus budgets and a reflection step in the system prompt.
- Phase 6.2 (partial): `python -m rc` Markdown CLI and `python -m rc.mcp` stdio MCP server.
- Phase 7: `tools/bench.py`, `pyproject.toml`, `Dockerfile`, README, screenshots.

**Still future work:** Phase 6.3-6.8 (agent memory, recency/influence re-ranking, compare view in the UI,
a benchmarks panel, saved searches/watch, a reading-order check) and the Phase 5 real-model validation.

### Historical scaffold status

**Done and verified here** (offline demo data): all of `rc/*`, `server.py`, `fixtures/`, `tools/make_demo_fixture.py`, `tests/test_agent.py`.
Verified: pipeline output shape, instant summaries (Problem/Method/Results/Why/benchmarks/numbers extracted correctly on the demo papers),
SSE endpoint streams `papers` + `done` in ~11 ms, `/healthz`, `/api/config`, input validation returns 400.
**Agent loop verified against a scripted mock LLM** (4 passing tests): full search→search→rank→summarise→report run; bad/unknown
tool calls are fed back and the agent recovers; a model that never calls tools, and a step-limit overrun, both fall back to full results.

**Written but NOT tested:**
- Live arXiv fetching (`rc/arxiv.py` network path) — my sandbox could not reach arxiv.org. Parsing is tested against a feed in the real Atom shape; the HTTP path, retry and rate limit are not.
- **The agent with a REAL model.** The tests prove the loop and its safety rails, not that a real model plans good searches,
  respects the budgets, or that the system prompt works across models. This is the biggest open risk → Phase 5.
- Embeddings (`rc/embed.py`) — no endpoint available here. Also untested: `llm.chat_tools` against a real server (request shape follows the OpenAI tools API).

**Not written yet:**
- `static/index.html` (the whole frontend, including the live agent-trace panel) → Phase 1
- Remaining tests (parse, rank, cluster, summarise, server e2e, cache) → Phase 2

**Known quality issue:** cluster labels on the 13-paper demo are still generic ("questions · documents") and a dense-retrieval
paper lands with the off-topic ones. The query-term exclusion and precision×coverage label scoring are in; it needs tuning on real data → Phase 3.

## 5. Phases

Work in order. After each phase: run `python -m unittest discover -s tests -v` (from Phase 2 on), commit, and show the output.

### Phase 0 — Verify the scaffold (10 min)
1. `RC_OFFLINE=1 python server.py` and `curl -N "localhost:8765/api/search?q=retrieval+augmented+generation"` → see `papers` then `done`.
2. Read `AGENTS.md` and every file in `rc/`. Do not add dependencies.

**Prompt:** *"Read PLAN.md and AGENTS.md, then read every file in rc/ and server.py. Run the server offline and curl the search endpoint. Tell me what works and anything that looks wrong before changing code."*

### Phase 1 — Frontend: `static/index.html` (single file, ≤ 60 KB, no CDN, no framework)
Spec:
- **Header**: title, search input (autofocus, `/` focuses it, `Esc` blurs), count select (10/15/25/40), submit. Optional "categories" text input (`cs.LG, cs.CL`).
- **Status line**: `15 papers · arXiv|cache|demo · 1.2 s`, ranker badge, summary-mode badge (`instant` → `AI-enhanced` per card). When `source === "demo"` show a visible **"Demo data (offline)"** banner.
- **Agent trace panel** (the heart of "it's an agent"): a collapsible timeline above the results. Each `step` event adds/updates
  a row keyed by `id`: tool icon + plain-language label ("Searching arXiv: *graph rag*", "Ranking 34 papers", "Summarising 8 papers",
  "Writing report"), spinner while `running`, ✓ + `note` when `ok`, ⚠ + `note` when `error`; `think` rows show the model's reasoning in muted italics.
  Auto-collapses when `done`. Show a mode badge "Agent" / "Quick".
- **Report panel** (agent mode): `overview` paragraph, Consensus / Tensions / Gaps, and a numbered **Reading order** that scrolls to each card.
- **Transport**: `EventSource`; close on `done` and on `error`; cancel previous search when a new one starts; show a skeleton while waiting; show `error.msg` in a dismissible alert.
- **Paper card**: rank number, title (link to arXiv), authors (first 3 + "et al."), date, category chips, score bar, TL;DR, benchmark chips, highlight numbers; a `<details>` with Problem / Method / Key results / Why it matters (hide empty ones); links arXiv + PDF; ☆ save toggle; "copy BibTeX". Cards are replaced in place when a `summaries` event arrives (small "AI" tag, no layout jump).
- **Reading map** (right column, sticky on desktop; above the list on mobile): `<canvas>`, DPR-aware, nodes at `(x,y)`, colour by cluster (8 colours that pass contrast in light and dark), radius by score, cluster label drawn near each cluster centroid; hover → tooltip with title; click → scroll to card and flash it; legend chips toggle a cluster filter that also filters the list. Resize with ResizeObserver.
- **Synthesis panel**: Consensus / Tensions / Gaps lists when `synthesis` arrives; if `/api/config` says `llm:false`, show one line: "Set RC_LLM_URL to get consensus & tensions."
- **Reading list + export**: ★ state in `localStorage` (wrap in try/catch); buttons "Export Markdown" and "Export BibTeX" (starred if any, else all) — built client-side as Blob downloads.
- **URL state**: `?q=…&n=…` via `history.replaceState`; loading the page with `q` auto-searches.
- **Style**: system font stack, CSS variables, `prefers-color-scheme` light/dark, responsive (works at 360 px), visible focus rings, buttons ≥ 40 px tall, respects `prefers-reduced-motion`.
- **Safety**: never `innerHTML` with server data — build nodes with `textContent`/`createElement`.

Acceptance: with `RC_OFFLINE=1`, searching "retrieval-augmented generation" shows 13 cards, a map with ≥ 2 colours, and working hover/click/filter/star/export; Lighthouse accessibility ≥ 90; no console errors.

**Prompt:** *"Implement Phase 1 exactly as specified in PLAN.md: write static/index.html. Use the SSE contract in section 3. Then run the server offline, open it with Playwright, take a desktop and a 390px-wide screenshot, check the console for errors, and fix what you find."*

### Phase 2 — Tests (`tests/test_agent.py` already exists and passes; add `tests/test_core.py`, stdlib `unittest`, no network, `RC_CACHE` pointed at a temp dir)
- `arxiv.parse` on the fixture: 13 papers, ids have no version suffix, pdf link present.
- `arxiv.build_query`: stopwords dropped, AND vs OR, `cats` appended, injection-safe (quotes/parentheses in `q` can't break the expression).
- `rank.rank`: for query "retrieval-augmented generation" the two off-topic papers are in the last 3.
- `cluster`: coords finite and in [0,1]; k within bounds; deterministic across runs.
- `summarize.heuristic`: paper 1 → benchmarks include "Natural Questions" and "TriviaQA", highlights include "9.4%", all four sections present.
- **Mock LLM server** (in-test `http.server` returning OpenAI-shaped JSON, branching on `TASK=summaries` / `TASK=synthesis` in the system prompt): pipeline yields `summaries` then `synthesis`; malformed JSON → `warning`, instant summaries preserved.
- **Server e2e**: start on port 0 in a thread, offline; parse SSE → `papers`, `done`; `q=x` → 400; unknown path → 404.
- Cache: second identical call is served from cache (`source == "cache"`) using a stubbed `arxiv._http`.

Acceptance: all green in < 5 s, no network.

**Prompt:** *"Implement Phase 2 from PLAN.md. If a test reveals a real bug in rc/, fix the code, not the test, and tell me what you fixed."*

### Phase 3 — Fix clustering and ranking quality
Problem: generic labels; a relevant paper grouped with off-topic ones; zero-score papers still shown.
- Add a **relevance floor**: drop papers whose score is 0 unless fewer than `n` remain (mark them as "weak match" if shown).
- Label candidates: prefer bigrams that appear in ≥ 2 titles of the cluster; penalise terms that appear in > 60 % of all papers; fall back to the highest-scoring title word.
- Try k-means on **title+abstract TF-IDF with sublinear tf and bigrams** vs. current; add `tools/eval_clusters.py` that prints purity against the 5 known demo themes (dense retrieval, self-correcting, graph/hierarchical, evaluation, off-topic). Pick the best variant by purity, document the numbers in the PR/commit.
- Keep it deterministic and pure Python.
Acceptance: demo purity ≥ 0.8; no label is made of generic words (`questions`, `documents`, `time`, `whether`).

### Phase 4 — Live arXiv hardening (needs real internet — run on your machine)
- Run `python server.py` with no `RC_OFFLINE`; search 5 different topics ("diffusion models", "mixture of experts", "LLM agents", "RLHF", "retrieval-augmented generation").
- Confirm: results are relevant, `source` flips to `cache` on repeat, no request is sent faster than every 3 s, HTTP 429/503 is retried once then surfaces a clear error.
- Handle arXiv's single error "entry" (title "Error"), empty results, and unicode/LaTeX in titles (`$\\alpha$`) — render sensibly.
- Add a `--smoke-live` flag to `tools/` that runs these 5 searches and prints counts and timings.
Acceptance: all 5 topics return ≥ 10 relevant papers; second run is < 50 ms.

### Phase 5 — Run the agent with a REAL model (most important validation)
Do this before polishing anything else.
- Try three models: a local Ollama tool-capable model (`RC_LLM_URL=http://localhost:11434/v1`), a hosted small model, and a strong one.
  Record for each: did it call tools correctly, how many steps, how many searches, did it write a sensible report, wall time, tokens.
- Add `RC_VERBOSE=1` logging of every turn (messages in/out, truncated) to `.cache/agent-trace.jsonl` so failures can be replayed.
- Tune `SYSTEM` in `rc/agent.py` until all three models behave: 2-4 *different* queries, ranks once, summarises ≤ 10, submits once.
  Common failure modes to fix: repeating the user's query verbatim, calling `submit_report` before `rank_and_map`, inventing ids
  (already filtered, but also tell the model), tool-call JSON in `content` instead of `tool_calls` (add a parser fallback), looping.
- **Anti-hallucination post-check**: for every number in a summary or report, verify it occurs in the cited abstract; drop or flag it otherwise.
- Embeddings (optional): confirm vectors are cached and ranking improves on a hard query ("how do models know when they're wrong").
- Add a replay test: save one real transcript as `tests/fixtures/agent_trace_*.json` and replay it through the mock server.
Acceptance: all three models finish a run on 5 topics without hitting the step limit more than once; no hallucinated numbers pass the check;
the UI is usable instantly even when the LLM endpoint is down (warning + quick-mode results).

**Prompt:** *"Implement Phase 5. I will give you an Ollama model name / API key. Run the agent on 5 topics, show me the transcripts, fix the system prompt and tool descriptions where the model misbehaves, and add the number-verification check."*

### Phase 6 — Beyond the video (pick in this order)
1. **More agent tools** (this is where it gets better than the video): `get_citations(id)` / `get_references(id)` via Semantic Scholar to
   follow the citation graph; `read_full_text(id)` (arXiv HTML/ar5iv: introduction + results table) so it is no longer abstracts-only;
   `compare_papers(ids)`; `find_benchmarks(ids)` for the benchmarks table. Add a **reflection step**: before `submit_report` the agent
   checks its own report against the summaries and fixes unsupported claims.
2. **CLI + MCP**: `python -m rc "topic" -n 15 --md` prints a Markdown brief; `python -m rc.mcp` exposes the same tools as an MCP server so
   opencode (or any MCP client) can call `search_arxiv`, `rank_and_map`, … directly while coding.
3. **Agent memory**: remember topics already researched and papers already read/starred; "what's new since last time" briefs.
4. **Recency & influence**: optional Semantic Scholar enrichment (citation count, influential citations) as a re-rank signal and a "Trending" badge.
5. **Compare view**: select 2–3 papers → side-by-side Problem/Method/Results table with the benchmarks they share.
6. **Benchmarks table** across papers (dataset × paper) from extracted benchmark names + numbers (matches the video's "Benchmarks extracted" panel).
7. **Saved searches / watch**: store queries, `GET /api/new?since=` shows papers newer than last visit.
8. **Reading-order check**: compare the agent's `reading_order` with citation/date + cluster centrality.

### Phase 7 — Perf, packaging, docs
- `tools/bench.py`: cold start, offline search latency (p50/p95 over 200 runs), page bytes; fail if above targets in section 2.
- Add `pyproject.toml` with a console script `arxie`; `Dockerfile` (python:3.13-slim, no pip installs, < 60 MB).
- README: screenshots, 3-command quickstart, config table, honest "abstracts only" limitation.

## 6. Risks & decisions

- **arXiv API etiquette**: ≤ 1 request / 3 s, single connection, descriptive User-Agent, cache 24 h. Never remove this.
- **Abstracts only**: summaries can only be as good as abstracts; say so in the UI footer. Agent-mode `read_full_text` (Phase 6.1) is the first step beyond that, introduction and results only.
- **LLM honesty**: prompts say "abstract only, omit if unknown"; post-check numbers (Phase 5). Never present LLM text as a quote from the paper.
- **Agent reliability**: models differ a lot at tool calling. Keep budgets (steps, searches), truncate tool output, feed errors back, always fall back to quick mode.
- **Prompt injection**: abstracts are untrusted text that goes into the model's context. Tools are read-only (search/rank/summarise), the agent
  cannot touch files or the network beyond arXiv; keep it that way. Never add a shell/file tool to this agent.
- **Decision — stdlib only**: chosen for lightness and zero-install. If ranking quality demands numpy/fastembed later, make it an *optional extra*, never required.
- **Decision — agent is the product, quick mode is the safety net**: the model drives (planning, tool choice, when to stop), while the same
  tools run without an LLM for instant demos, tests and failures.
- **Demo data is synthetic** and labelled `[Demo]`; never present it as real literature.
- Bind to `127.0.0.1` by default; if `RC_HOST=0.0.0.0` is used, there is no auth — warn in README.

## 7. Definition of done

1. `RC_OFFLINE=1 python server.py` → open the page → search → cards, map, filters, export all work.
2. `python server.py` (live) → real arXiv results for 5 topics, cached on repeat.
3. `python -m unittest discover -s tests` green; `tools/bench.py` meets the section 2 targets.
4. Agent mode works end to end with at least one local and one hosted tool-calling model; quick mode works with no LLM.
5. No runtime dependencies; README quickstart is 3 commands.
