"""python -m rc "topic" -n 15 --cats cs.LG --offline --md

Runs quick mode in the terminal and prints a Markdown brief (no LLM needed). Agent mode lives in the
web app; this is for scripts, notes and MCP-less environments.
"""
from __future__ import annotations

import argparse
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
    lines = [f"# Research brief: {_md(q)}", ""]
    if synth and synth.get("overview"):
        lines += [_md(synth["overview"]), ""]
    lines.append(f"*{len(papers)} papers · source {src} · {took} ms · ranker "
                 f"{payload.get('ranker')} · summaries {mode}*")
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
    return "\n".join(lines) + "\n"


def main(argv: list[str] | None = None) -> int:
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
    ap.add_argument("--offline", action="store_true", help="use the synthetic [Demo] papers")
    ap.add_argument("--md", action="store_true", help="print Markdown (the only format)")
    args = ap.parse_args(argv)
    q = " ".join(args.topic.split())
    if not 2 <= len(q) <= 200:
        ap.error("topic must be 2-200 characters")
    if args.offline:
        os.environ["RC_OFFLINE"] = "1"
    from . import arxiv, pipeline  # imported after --offline so the flag takes effect

    events: list[tuple[str, dict]] = []
    try:
        for event, data in pipeline.run(q, min(50, max(5, args.n)), args.cats):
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
    text = render(q, events)
    if not text:
        sys.stderr.write("error: the search returned nothing\n")
        return 1
    sys.stdout.write(text)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
