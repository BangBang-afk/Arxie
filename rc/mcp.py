"""python -m rc.mcp — expose the agent's tools over the Model Context Protocol (stdio).

Newline-delimited JSON-RPC 2.0: initialize, tools/list, tools/call. One working set per process, the
same budgets, truncation and read-only tools as the agent. Never a shell or file tool.

Add it to an MCP client (opencode, Claude Desktop, ...) as a stdio server:
    command: python, args: ["-m", "rc.mcp"], cwd: this folder
"""
from __future__ import annotations

import json
import sys

from . import __version__, agent


def tools() -> list[dict]:
    return [
        {
            "name": t["function"]["name"],
            "description": t["function"]["description"],
            "inputSchema": t["function"]["parameters"],
        }
        for t in agent.TOOLS
    ]


def handle(st: agent.State, msg: dict) -> dict | None:
    """Answer one JSON-RPC message. Returns None for notifications (no id)."""
    mid = msg.get("id")
    method = msg.get("method")
    if method == "initialize":
        result = {
            "protocolVersion": "2024-11-05",
            "capabilities": {"tools": {}},
            "serverInfo": {"name": "arxie", "version": __version__},
        }
    elif method == "tools/list":
        result = {"tools": tools()}
    elif method == "tools/call":
        p = msg.get("params") or {}
        name = str(p.get("name") or "")
        args = p.get("arguments") if isinstance(p.get("arguments"), dict) else {}
        try:
            out, _ = agent._tool(st, name, args)
            result = {"content": [{"type": "text", "text": json.dumps(out)[:7000]}], "isError": False}
        except Exception as e:  # noqa: BLE001 - tool errors are results, not crashes
            text = " ".join(str(e).split())[:300] or e.__class__.__name__
            result = {"content": [{"type": "text", "text": text}], "isError": True}
    elif mid is None:
        return None  # e.g. notifications/initialized
    else:
        return {"jsonrpc": "2.0", "id": mid,
                "error": {"code": -32601, "message": f"unknown method {method!r}"}}
    return {"jsonrpc": "2.0", "id": mid, "result": result}


def main() -> None:
    from . import envload

    envload.load()  # the same .env as the web app and the CLI
    st = agent.State("", 15, "")
    for line in sys.stdin:
        line = line.strip()
        if not line:
            continue
        try:
            msg = json.loads(line)
        except ValueError:
            continue
        if not isinstance(msg, dict):
            continue
        out = handle(st, msg)
        if out is not None:
            sys.stdout.write(json.dumps(out) + "\n")
            sys.stdout.flush()


if __name__ == "__main__":
    main()
