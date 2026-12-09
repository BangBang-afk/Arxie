"""python -m rc "topic" -n 15 --cats cs.LG --since 12 --offline --md

Runs the same pipeline as the web app in the terminal: quick mode by default (no LLM needed),
--mode agent when a tool-calling model is configured, --json for machine-readable output.
"""
from __future__ import annotations

import argparse
import json
import os
import sys


def _md(text) -> str:
    return " ".join(str(text).split())


def render(q: str, events: list[tuple[str, dict]]) -> str:
    payload = next((d for e, d in events if e == "papers"), None)
    if payload is None:
        return ""
    synth = next((d for e, d in events if e == "synthesis"), None)
    done = next((d for e, d in events if e == "done"), {})
    papers = payload.get("papers") or []
    src = payload.get("source")
    took = done.get("took_ms", payload.get("took_ms", 0))
    mode = "AI" if payload.get("llm") else "instant"
    brief_mode = (synth or {}).get("mode")
    lines = [f"# Research brief: {_md(q)}", ""]
    if synth and synth.get("overview"):
        lines += [_md(synth["overview"]), ""]
    lines.append(f"*{len(papers)} papers · source {src} · {took} ms · ranker "
                 f"{payload.get('ranker')} · summaries {mode}"
                 + (f" · brief {brief_mode}" if brief_mode else "") + "*")
    if payload.get("clusters"):
        lines += ["", "## Themes", ""]
        lines += [f"- {_md(c['label'])} ({c['size']})" for c in payload["clusters"]]
    if papers:
        lines += ["", "## Papers", ""]
    for i, p in enumerate(papers, 1):
        weak = " (weak match)" if p.get("weak") else ""
        lines.append(f"{i}. **{_md(p['title'])}**{weak} — {p.get('published', '')} · score {p.get('score')}")
        lines.append(f"   [{_md(p['url'])}]({p['url']}) · [PDF]({p['pdf']})")
        s = p.get("summary") or {}
        if s.get("tldr"):
            lines.append(f"   {_md(s['tldr'])}")
        parts = [f"**{label}:** {_md(s[key])}" for key, label in
                 (("problem", "Problem"), ("method", "Method"), ("results", "Results"), ("why", "Why it matters"))
                 if s.get(key)]
        if parts:
            lines.append("   " + " ".join(parts))
        if s.get("benchmarks"):
            lines.append("   Benchmarks: " + ", ".join(_md(b) for b in s["benchmarks"]))
        if s.get("highlights"):
            lines.append("   Numbers: " + ", ".join(_md(b) for b in s["highlights"]))
        if s.get("unverified"):
            lines.append("   ⚠ Not in the abstract: " + ", ".join(_md(b) for b in s["unverified"]))
    if synth:
        for key, heading in (("consensus", "Consensus"), ("tensions", "Tensions"), ("gaps", "Gaps")):
            if synth.get(key):
                lines += ["", f"## {heading}", ""]
                lines += [f"- {_md(x)}" for x in synth[key]]
        if synth.get("unverified_numbers"):
            lines += ["", "> ⚠ Not in the abstracts: " + ", ".join(_md(x) for x in synth["unverified_numbers"])]
        order = synth.get("reading_order") or []
        by_id = {p.get("id"): p for p in papers}
        ordered = [by_id[i] for i in order if i in by_id]
        if ordered:
            lines += ["", "## Reading order", ""]
            lines += [f"{i}. {_md(p.get('title', 'Untitled'))}"
                      for i, p in enumerate(ordered, 1)]
        if synth.get("next_queries"):
            lines += ["", "## Try next", ""]
            lines += [f"- {_md(x)}" for x in synth["next_queries"]]
    return "\n".join(lines) + "\n"


def as_json(q: str, events: list[tuple[str, dict]]) -> str:
    """Full result as JSON: payload, synthesis, warnings and timing."""
    payload = next((d for e, d in events if e == "papers"), None) or {
        "query": q, "papers": [], "clusters": [],
    }
    out = dict(payload)
    synth = next((d for e, d in events if e == "synthesis"), None)
    if synth is not None:
        out["synthesis"] = synth
    done = next((d for e, d in events if e == "done"), {})
    out["took_ms"] = done.get("took_ms", payload.get("took_ms", 0))
    out["warnings"] = [d.get("msg") for e, d in events if e == "warning" and d.get("msg")]
    return json.dumps(out, indent=2, ensure_ascii=False) + "\n"


def main(argv: list[str] | None = None) -> int:
    from . import envload

    envload.load()  # .env first: RC_LLM_* decides the mode and RC_CACHE the cache path
    for stream in (sys.stdout, sys.stderr):  # briefs contain · and ⚠; Windows pipes are often cp1252
        try:
            stream.reconfigure(encoding="utf-8", errors="replace")
        except (AttributeError, ValueError):
            pass
    ap = argparse.ArgumentParser(
        prog="python -m rc", description="Print a Markdown research brief from the quick pipeline."
    )
    ap.add_argument("topic", help="the topic, 2-200 characters")
    ap.add_argument("-n", type=int, default=15, help="papers to keep, 5-50 (default 15)")
    ap.add_argument("--cats", default="", help="optional arXiv categories, e.g. cs.LG,cs.CL")
    ap.add_argument("--since", type=int, default=0,
                    help="only papers from the last N months, 0-120 (default 0 = any time)")
    ap.add_argument("--mode", choices=("auto", "agent", "quick"), default="auto",
                    help="auto = agent when a model is configured (default)")
    ap.add_argument("--offline", action="store_true", help="use the synthetic [Demo] papers")
    ap.add_argument("--md", action="store_true", help="print Markdown (the default)")
    ap.add_argument("--json", action="store_true", help="print the full result as JSON instead")
    args = ap.parse_args(argv)
    q = " ".join(args.topic.split())
    if not 2 <= len(q) <= 200:
        ap.error("topic must be 2-200 characters")
    if args.offline:
        os.environ["RC_OFFLINE"] = "1"
    if not 0 <= args.since <= 120:
        ap.error("--since must be 0-120 months")
    from . import agent, arxiv, llm, pipeline  # imported after --offline so the flag takes effect

    use_agent = args.mode == "agent" or (args.mode == "auto" and llm.enabled())
    if args.mode == "agent" and not llm.enabled():
        sys.stderr.write("error: agent mode needs RC_LLM_URL and RC_LLM_MODEL; use --mode quick\n")
        return 1
    events: list[tuple[str, dict]] = []
    try:
        stream = agent.run(q, min(50, max(5, args.n)), args.cats, args.since) if use_agent \
            else pipeline.run(q, min(50, max(5, args.n)), args.cats, since_months=args.since)
        for event, data in stream:
            if event == "warning":
                sys.stderr.write(f"warning: {data.get('msg')}\n")
            elif event == "error":
                sys.stderr.write(f"error: {data.get('msg')}\n")
                return 1
            else:
                events.append((event, data))
    except arxiv.ArxivError as e:
        sys.stderr.write(f"error: {e}\n")
        return 1
    if args.json:
        sys.stdout.write(as_json(q, events))
        return 0
    text = render(q, events)
    if not text:
        sys.stderr.write("error: the search returned nothing\n")
        return 1
    sys.stdout.write(text)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
