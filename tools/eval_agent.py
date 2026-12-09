"""Validate the agent's guarantees: scripted failure modes offline, any real model with --live.

Offline (no network, no model) this starts a tiny OpenAI-compatible endpoint that plays four models:

  good      a tool call placed in `content` (local-model style), then rank_and_map, then submit_report
  refuses   never calls a tool: the agent must nudge, then warn, then still show a papers page
  bogus     calls a tool that does not exist: the error goes back to the model and the run continues
  crash     the endpoint returns 500: a warning and the quick-mode fallback, never a traceback

Each scenario must produce a papers event and a done event, and the expected warnings/report.
Exit code 0 = every check holds.

Live: python tools/eval_agent.py --live --url http://localhost:11434/v1 --model llama3.1
runs the topic against a real endpoint (on the demo papers, so it is cheap and reproducible) and
prints what actually happened. A missing report is reported as a failure, not smoothed over.
"""
from __future__ import annotations

import argparse
import json
import os
import sys
import tempfile
import threading
import time
from collections import Counter
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)


def tool_call(name: str, args: dict) -> dict:
    return {
        "role": "assistant",
        "content": "",
        "tool_calls": [
            {"id": "c_" + name, "type": "function",
             "function": {"name": name, "arguments": json.dumps(args)}}
        ],
    }


def report() -> dict:
    return tool_call("submit_report", {"overview": "A short survey of the topic.", "reading_order": []})


class Scripted(BaseHTTPRequestHandler):
    """One /chat/completions endpoint whose behaviour is chosen by `mode`."""

    mode = "good"

    def log_message(self, *a):
        pass

    def reply(self, turn: int) -> dict:
        if self.mode == "refuses":
            return {"role": "assistant", "content": "I can only answer in prose, not with tools."}
        if self.mode == "bogus":
            # one content-only call to a tool that does not exist, then recover and finish
            if turn == 0:
                return {"role": "assistant",
                        "content": '{"name": "make_coffee", "arguments": {"size": "large"}}'}
            return report()
        if self.mode == "good":
            if turn == 0:
                return {"role": "assistant",
                        "content": json.dumps({"name": "search_arxiv", "arguments": {"query": "graph retrieval"}})}
            if turn == 1:
                return tool_call("rank_and_map", {})
            return report()
        return report()

    def do_POST(self):
        n = int(self.headers.get("Content-Length") or 0)
        try:
            payload = json.loads(self.rfile.read(n) or b"{}")
        except ValueError:
            payload = {}
        if self.mode == "crash":
            self.send_error(500, "scripted outage")
            return
        turns = sum(1 for m in payload.get("messages") or [] if m.get("role") == "assistant")
        body = json.dumps({"choices": [{"message": self.reply(turns)}]}).encode()
        self.send_response(200)
        self.send_header("Content-Type", "application/json")
        self.send_header("Content-Length", str(len(body)))
        self.end_headers()
        self.wfile.write(body)


def events_for(mode: str, topic: str) -> list[tuple[str, dict]]:
    from rc import agent

    Scripted.mode = mode
    os.environ.update(
        RC_OFFLINE="1",
        RC_LLM_URL=f"http://127.0.0.1:{Scripted.port}/v1",  # type: ignore[attr-defined]
        RC_LLM_MODEL=f"scripted-{mode}",
        RC_AGENT_STEPS="6",
    )
    os.environ.pop("RC_LLM_KEY", None)
    os.environ.pop("RC_EMBED_URL", None)
    return list(agent.run(topic, 10))


def check(mode: str, events: list[tuple[str, dict]]) -> list[tuple[bool, str]]:
    names = [e for e, _ in events]
    payload = next((d for e, d in events if e == "papers"), None) or {}
    steps = [d for e, d in events if e == "step" and d.get("status") in ("ok", "error")]
    tools = [d.get("tool") for d in steps]
    warnings = [d.get("msg", "") for e, d in events if e == "warning"]
    report_evt = next((d for e, d in events if e == "synthesis"), None)
    checks = [
        (bool(payload.get("papers")), "papers event with results"),
        (names[-1] == "done", "done event last"),
    ]
    if mode == "good":
        checks += [
            ("search_arxiv" in tools, "content-only tool call recovered"),
            ("rank_and_map" in tools, "ranked the working set"),
            (report_evt is not None, "report submitted"),
            (not warnings, "no warnings"),
        ]
    elif mode == "bogus":
        bad = [d for d in steps if d.get("tool") == "make_coffee"]
        checks += [
            (bool(bad) and bad[0].get("status") == "error", "unknown tool surfaced as an error step"),
            (report_evt is not None, "recovered and submitted the report"),
        ]
    elif mode == "refuses":
        # No model report: the fallback pipeline supplies the rule-based brief instead.
        brief = report_evt or {}
        checks += [
            (any("step limit" in w for w in warnings), "nudged, then warned about the step limit"),
            (brief.get("mode") == "extractive" and "no model" in str(brief.get("overview", "")),
             "no model-written report; the extractive brief stands in"),
        ]
    elif mode == "crash":
        checks += [
            (any("Agent stopped" in w for w in warnings), "model failure became a warning"),
        ]
    return checks


def live(args) -> int:
    from rc import agent

    if not (args.url and args.model):
        print("--live needs --url and --model (or RC_LLM_URL / RC_LLM_MODEL)")
        return 1
    os.environ.update(RC_LLM_URL=args.url, RC_LLM_MODEL=args.model, RC_AGENT_STEPS="8", RC_OFFLINE="1")
    os.environ.pop("RC_LLM_KEY", None)
    os.environ.pop("RC_EMBED_URL", None)
    print(f"live: {args.model} at {args.url} on the demo papers, topic {args.topic!r}")
    t0 = time.time()
    events = list(agent.run(args.topic, 10))
    took = time.time() - t0
    steps = [d for e, d in events if e == "step" and d.get("status") in ("ok", "error")]
    tools = Counter((d.get("tool"), d.get("status")) for d in steps)
    warnings = [d.get("msg", "") for e, d in events if e == "warning"]
    payload = next((d for e, d in events if e == "papers"), None) or {}
    report_evt = next((d for e, d in events if e == "synthesis"), None)
    print(f"  {took:5.1f} s · {len(steps)} tool steps · {len(payload.get('papers') or [])} papers")
    for (name, status), n in sorted(tools.items()):
        print(f"    {name or '(none)':18s} {status:6s} x{n}")
    print(f"  report submitted: {'yes' if report_evt else 'NO'}")
    if report_evt and report_evt.get("unverified_numbers"):
        print(f"  unverified numbers: {', '.join(report_evt['unverified_numbers'])}")
    for w in warnings:
        print(f"  warning: {w}")
    ok = bool(payload.get("papers")) and report_evt is not None and not any("Agent stopped" in w for w in warnings)
    print(f"\nRESULT: {'PASS' if ok else 'FAIL'} (a real model may still need a better prompt; this is what happened)")
    return 0 if ok else 1


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--live", action="store_true", help="run one topic against a real endpoint")
    ap.add_argument("--url", default=os.environ.get("RC_LLM_URL", ""))
    ap.add_argument("--model", default=os.environ.get("RC_LLM_MODEL", ""))
    ap.add_argument("--topic", default="retrieval-augmented generation")
    args = ap.parse_args()

    os.environ["RC_CACHE"] = os.path.join(tempfile.mkdtemp(prefix="rc_eval_agent_"), "cache.sqlite")
    if args.live:
        return live(args)

    srv = ThreadingHTTPServer(("127.0.0.1", 0), Scripted)
    Scripted.port = srv.server_port  # type: ignore[attr-defined]
    threading.Thread(target=srv.serve_forever, daemon=True).start()
    failed = False
    try:
        for mode in ("good", "refuses", "bogus", "crash"):
            events = events_for(mode, "graph retrieval")
            checks = check(mode, events)
            print(f"{mode}:")
            for ok, label in checks:
                failed |= not ok
                print(f"  {'PASS' if ok else 'FAIL'}  {label}")
            print()
    finally:
        srv.shutdown()
        srv.server_close()
    print(f"RESULT: {'FAIL' if failed else 'PASS'}")
    return 1 if failed else 0


if __name__ == "__main__":
    raise SystemExit(main())
