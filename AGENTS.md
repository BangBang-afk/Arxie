# Arxie — agent instructions

Local **AI research agent** web app: an LLM with tools (`rc/agent.py`) plans arXiv searches, ranks, clusters, summarises and writes a brief; the UI shows its steps and a clustered "reading map".
`rc/pipeline.py` is the no-LLM "quick mode" and the agent's fallback; both share `pipeline.analyze()`.
**The build plan is in `PLAN.md`; follow its phases in order.** Architecture, SSE contract and env vars are in PLAN.md section 3.

## Rules
- **Zero runtime dependencies.** Python standard library only (3.10+). Do not add `pip` packages, numpy, Flask, or a JS framework/CDN. Optional extras must be import-guarded and never required.
- Frontend is a single `static/index.html`, no build step. Never put server data into `innerHTML`; use `textContent`/`createElement`.
- Never remove or weaken arXiv politeness: ≥ 3 s between requests, descriptive User-Agent, SQLite cache.
- The agent is the product: the **model** chooses tools. Keep tools read-only, outputs truncated, step/search budgets enforced, tool errors returned to the model, and the fallback to quick mode intact. Never give this agent a shell or file tool (abstracts are untrusted text).
- Quick mode must stay usable and fast with no LLM (`RC_LLM_URL` unset); LLM/embedding failures become `warning` events, never a blank screen.
- Agent loop changes must keep `tests/test_agent.py` green (scripted mock LLM, no network).
- Demo fixture papers are synthetic (`[Demo]`, ids `9999.*`). Never present them as real. Regenerate with `python tools/make_demo_fixture.py`.
- Keep modules small and typed; match the existing style. Fix bugs in code rather than loosening tests.

## Commands
- Run offline demo: `RC_OFFLINE=1 python server.py` → http://127.0.0.1:8765
- Run live: `python server.py`
- Tests: `python -m unittest discover -s tests -v` (no network; set `RC_CACHE` to a temp path in tests)
- Smoke: `curl -N "localhost:8765/api/search?q=retrieval+augmented+generation"`

## Definition of done for any change
Tests pass, no new dependency, page still < 60 KB, offline search still < 50 ms, and you showed the command output.
