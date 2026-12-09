# Arxie

A local AI research agent for arXiv. Give it a topic and it ranks papers, groups them into themes on a
reading map, summarises the abstracts, and writes a short cross-paper brief.

Runs with **zero runtime dependencies** (Python 3.10+ standard library only) and needs **no API key** in
quick mode. Add a tool-calling model and Arxie plans its own searches instead.

![Arxie showing the research brief and the reading map](docs/screenshot-desktop.png)

[Dark mode](docs/screenshot-dark.png) · [Mobile](docs/screenshot-mobile.png)

## Features

- **arXiv search** with an AND query first, an OR fallback, a recency window, and polite requests
  (≥ 3 s apart, 24 h SQLite cache).
- **Hybrid ranking** — BM25 + TF-IDF + phrase match, optional embeddings, optional citation counts
  (`RC_S2_ENRICH=1`), and a relevance floor that drops off-topic results instead of padding the list.
- **Reading map** — papers clustered by theme, labelled from their titles, filterable from the legend.
- **Why it ranked** — every card lists the query words found in its title or abstract, plus the score
  parts (word overlap, text similarity, phrase) behind its position.
- **Structured summaries** — TL;DR, problem, method, results, why it matters, benchmarks and numbers,
  computed instantly from abstracts; optionally upgraded by an LLM.
- **Extractive brief** — consensus, tensions, gaps and a suggested reading order derived by rules from
  the ranked set, so even quick mode ends with a cross-paper brief. No model, no key, no network.
- **Compare and benchmarks** — pick 2–3 papers for a side-by-side Problem/Method/Results table, or
  browse a benchmark × paper index built from the same summaries.
- **Search memory** — remembers which papers you have seen for each query and shows how many are new
  on the next run.
- **Optional agent** — a tool-calling model decides which searches to run and when it has enough to
  write the brief. Every failure falls back to quick mode.
- **Exports** — Markdown brief, BibTeX reading list and the full result as JSON; stars persist locally.
- **Model cache** — summaries and briefs are cached for 30 days, keyed by paper, model and prompt
  version, so a repeat search costs no tokens.
- **CLI and MCP** — the same pipeline from a terminal or as an MCP server.

## Run it

**You need one thing: Python 3.10 or newer.** No `pip install`, no API key, no build step.

### 1. Get the code

```bash
git clone https://github.com/BangBang-afk/Arxie.git
cd Arxie
```

Not a git user? On GitHub use **Code → Download ZIP**, unzip it, and use `run.bat` (Windows) or
`./run.sh` (macOS/Linux) from that folder. Nothing is installed.

### 2. Start it

**Windows:** double-click `run.bat`, or run:

```powershell
python start.py
```

**macOS / Linux:**

```bash
chmod +x run.sh   # only the first time
./run.sh
```

Or use `python3 start.py` directly on any system.

Arxie prints the address and opens it for you: **<http://127.0.0.1:8765>**. If that port is busy it
picks the next free one and opens that instead.

### 3. Type a topic and press Enter

The first live search can take a few seconds. Arxie waits at least three seconds between arXiv
requests, and no key or account is needed.

### No network? Use the demo

```bash
python start.py --offline
# Windows: run.bat --offline
```

This uses labelled synthetic `[Demo]` papers, so every screen works without a single network request.
Stop the server with **Ctrl+C**; start it again with the same command.

> **Python not installed?** Get it from <https://www.python.org/downloads/>. On Windows, tick
> “Add Python to PATH” during setup. Then reopen the terminal.

## Optional: let a model drive

Quick mode already works with no key. For the full agent, copy `.env.example` to `.env` and set two
lines:

```bash
RC_LLM_URL=http://localhost:11434/v1
RC_LLM_MODEL=llama3.1
```

Then start Arxie exactly as before (`python start.py`). Any OpenAI-compatible endpoint with tool
calling works — Ollama, LM Studio, vLLM, OpenRouter or OpenAI.

One-off alternative without a `.env` file:

```bash
RC_LLM_URL=http://localhost:11434/v1 RC_LLM_MODEL=llama3.1 python start.py
```

```powershell
$env:RC_LLM_URL="http://localhost:11434/v1"; $env:RC_LLM_MODEL="llama3.1"; python start.py
```

The agent can search arXiv, read abstracts, rank and map the working set, summarise papers, read full
text for up to three papers, follow citations and references one hop out, compare papers, extract
benchmarks, and submit the final report. All tools are read-only and budgeted.

See `.env.example` for OpenAI, OpenRouter, LM Studio and vLLM examples.

### CLI

```bash
python -m rc "retrieval-augmented generation" -n 15 --md
```

Options include `--offline`, `--json`, `--since 12`, `--cats cs.LG,cs.CL`, and `--mode agent`.

### MCP

```bash
python -m rc.mcp
```

Exposes the same tools over the Model Context Protocol (stdio) for opencode, Claude Desktop and other
MCP clients.

## Configuration

Environment variables win over a local `.env` (see `.env.example`). The server, `python -m rc` and
`python -m rc.mcp` all load it; point `RC_ENV_FILE` at another file to override which one.

| Variable | Default | Meaning |
|---|---|---|
| `RC_PORT` | `8765` | HTTP port |
| `RC_HOST` | `127.0.0.1` | Bind address. `0.0.0.0` exposes an app **without authentication** |
| `RC_OFFLINE` | unset | `1` = synthetic `[Demo]` papers, no network |
| `RC_CACHE` | `.cache/rc.sqlite` | SQLite response cache (24 h TTL) |
| `RC_ENV_FILE` | `./.env` | Which env file to load |
| `RC_ARXIV_URL` | `https://export.arxiv.org/api/query` | arXiv endpoint override |
| `RC_SSE_PING` | `10` | Seconds of stream silence before a keepalive comment |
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
| `RC_S2_KEY` | unset | Semantic Scholar API key (optional) |
| `RC_S2_ENRICH` | unset | `1` = attach citation counts to live results (one batched request) |

## API

`GET /api/search?q=<topic>&n=<5..50>&cats=<cs.LG,cs.CL>&since=<0..120>&mode=auto|agent|quick`
streams Server-Sent Events:

| Event | Payload |
|---|---|
| `papers` | ranked papers, clusters, map coordinates, instant summaries |
| `summaries` | `{paper_id: summary}` batches as an LLM finishes |
| `synthesis` | `{overview, consensus, tensions, gaps, reading_order, mode}`; `mode:"extractive"` in quick mode |
| `step` | agent step (agent mode only) |
| `progress` | search progress before results exist (agent mode) |
| `warning` | non-fatal degradation |
| `error` | fatal search error |
| `done` | `{took_ms}` |

Also available: `GET /healthz`, `GET /api/config`, `GET /api/status`, `GET /api/cache`,
`POST /api/cache/clear`, and `GET /` for the app.

## Security

- Binds **127.0.0.1** by default. There is no login, so `RC_HOST=0.0.0.0` exposes an unauthenticated
  app; use it only on a network you trust.
- Requests with a `Host` that is not loopback are refused (unless you bound a public interface on
  purpose), so a rebound DNS name cannot drive the API.
- `POST /api/cache/clear` refuses a cross-origin `Origin` header.
- Every response sends `Content-Security-Policy` (`default-src 'none'`, inline CSS/JS only),
  `X-Content-Type-Options: nosniff`, `X-Frame-Options: DENY` and `Referrer-Policy: no-referrer`.
  API replies are `Cache-Control: no-store`.
- Tools are read-only, parameters are clamped, and model-written numbers are checked against the
  abstracts before they reach the page.

## Docker

```bash
docker build -t arxie .
docker run --rm -p 8765:8765 arxie
```

The image uses `python:3.13-slim`, installs nothing, and runs `python server.py`.

## Development

```bash
python -m unittest discover -s tests -v   # offline, no network
python tools/eval_clusters.py             # clustering purity on the demo fixture
python tools/bench.py                     # latency and page weight gates
python tools/eval_agent.py                # scripted agent failure modes
python tools/smoke_live.py                # live arXiv politeness + cache
```

`tools/eval_agent.py --live --url … --model …` runs a scripted topic against a real endpoint.
`.github/workflows/ci.yml` runs the test suite and both eval scripts on Ubuntu and Windows for Python
3.10 and 3.13, plus the benchmark gate on Linux (shared Windows runners are too noisy for a latency
budget). Line endings are fixed to LF by `.gitattributes`, so the page-size gate measures the same
bytes on every OS.

## Limitations

- **Abstracts by default.** Instant summaries and the extractive brief only see the abstract. Agent mode
  can read full text (introduction and results) for a few papers; quick mode stays abstract-only.
- **The extractive brief is honest, not clever.** It reports what the ranked set contains (shared
  benchmarks, theme splits, recency, missing abstracts) and says so; it does not claim to reason about
  the science. Add a model when you want prose synthesis.
- **One-hop citation graph.** Citations and references are fetched once per paper from Semantic
  Scholar; there is no multi-hop traversal.
- **Citation counts are opt-in.** `RC_S2_ENRICH=1` adds one batched request per live search. If
  Semantic Scholar is rate-limited, the search keeps its relevance ranking and shows a warning.
- **No saved searches yet.** Runs feed the "new since last run" badge, but there is no watchlist.
- **Demo data is synthetic.** `RC_OFFLINE=1` uses hand-written `[Demo]` papers with ids `9999.*`.
- **Local single-user app.** No auth or database; progress lives in memory and `localStorage`.
- Real-model tuning is still manual. The agent's guarantees are tested offline against scripted models.

## License

MIT — see [LICENSE](LICENSE).
