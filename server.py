#!/usr/bin/env python3
"""Arxie server. Standard library only.

    python server.py                 # http://127.0.0.1:8765
    RC_OFFLINE=1 python server.py    # demo data, no network needed

Importing this module is cheap: http.server and the search stack are loaded by make_server()/main()
and by the first request that needs them, not at import time.
"""
from __future__ import annotations

import json
import os
import re
import sys
import urllib.parse

ROOT = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, ROOT)

from rc.envload import load as load_dotenv  # noqa: E402 - .env first: RC_PORT etc. come from it

load_dotenv()

CATS_OK = re.compile(r"^[A-Za-z.\-, ]{0,80}$")
# The page has no external assets at all: inline CSS and JS, images as data: URIs. Lock that down.
CSP = (
    "default-src 'none'; script-src 'unsafe-inline'; style-src 'unsafe-inline'; "
    "img-src 'self' data:; connect-src 'self'; base-uri 'none'; form-action 'none'; "
    "frame-ancestors 'none'"
)
_handler = None


def _write_sse(wfile, event: str, data) -> bool:
    """Write one SSE frame. Returns False when the client has gone away."""
    try:
        wfile.write(f"event: {event}\ndata: {json.dumps(data)}\n\n".encode())
        wfile.flush()
        return True
    except OSError:
        # A dropped client shows up as BrokenPipeError or ConnectionResetError, and on
        # Windows also as ConnectionAbortedError (WinError 10053): none may abort a search.
        return False


def _write_comment(wfile, text: str = "ping") -> bool:
    """Write an SSE comment frame: browsers ignore it, proxies keep the stream open."""
    try:
        wfile.write(f": {text}\n\n".encode())
        wfile.flush()
        return True
    except OSError:
        return False  # client went away (see _write_sse)


def _ping_seconds() -> float:
    """How long the stream may stay silent before a keepalive comment (RC_SSE_PING)."""
    try:
        return max(0.05, float(os.environ.get("RC_SSE_PING", "10")))
    except ValueError:
        return 10.0


def _handler_class():
    """Build the request handler once, on first use. Keeps `import server` light."""
    global _handler
    if _handler is not None:
        return _handler
    from http.server import BaseHTTPRequestHandler

    class Handler(BaseHTTPRequestHandler):
        server_version = "Arxie/0.1"

        def log_message(self, fmt, *args):  # quiet, one line per request
            if os.environ.get("RC_VERBOSE") == "1":
                sys.stderr.write("%s %s\n" % (self.address_string(), fmt % args))

        # -- helpers
        def _send(self, code: int, body: bytes, ctype: str, extra: dict | None = None):
            self.send_response(code)
            self.send_header("Content-Type", ctype)
            self.send_header("Content-Length", str(len(body)))
            self.send_header("X-Content-Type-Options", "nosniff")
            self.send_header("X-Frame-Options", "DENY")
            self.send_header("Referrer-Policy", "no-referrer")
            self.send_header("Content-Security-Policy", CSP)
            self.send_header("Permissions-Policy", "camera=(), microphone=(), geolocation=()")
            for k, v in (extra or {}).items():
                self.send_header(k, v)
            self.end_headers()
            self.wfile.write(body)

        def _json(self, code: int, obj):
            self._send(code, json.dumps(obj).encode(), "application/json", {"Cache-Control": "no-store"})

        def _host_ok(self) -> bool:
            """Refuse a Host we do not serve, so a rebound DNS name cannot reach the API."""
            bind = str((getattr(self.server, "server_address", None) or ("",))[0] or "")
            if bind in ("", "0.0.0.0", "::"):
                return True  # started on a public interface on purpose (Docker, LAN)
            host = (self.headers.get("Host") or "").strip()
            if host.startswith("["):
                name = host[1:].split("]", 1)[0]
            elif host.count(":") == 1:
                name = host.rsplit(":", 1)[0]
            else:
                name = host
            return name in {bind, "localhost", "127.0.0.1", "::1"}

        # -- routes
        def do_GET(self):  # noqa: N802
            from rc import embed, llm

            url = urllib.parse.urlparse(self.path)
            qs = urllib.parse.parse_qs(url.query)
            if not self._host_ok():
                return self._json(403, {"error": "unexpected Host header"})
            if url.path == "/":
                try:
                    with open(os.path.join(ROOT, "static", "index.html"), "rb") as f:
                        self._send(200, f.read(), "text/html; charset=utf-8", {"Cache-Control": "no-cache"})
                except OSError:
                    self._send(
                        404,
                        b"static/index.html is missing. The API still works: /api/search?q=...",
                        "text/plain; charset=utf-8",
                    )
            elif url.path == "/healthz":
                self._json(200, {"ok": True})
            elif url.path == "/api/config":
                self._json(
                    200,
                    {
                        "llm": llm.enabled(),
                        "agent": llm.enabled(),
                        "embeddings": embed.enabled(),
                        "offline": os.environ.get("RC_OFFLINE") == "1",
                    },
                )
            elif url.path == "/api/status":
                from rc import __version__, cache

                self._json(
                    200,
                    {
                        "ok": True,
                        "version": __version__,
                        "cache": cache.stats(),
                        "llm": llm.enabled(),
                        "embeddings": embed.enabled(),
                        "offline": os.environ.get("RC_OFFLINE") == "1",
                        "sse_ping_s": _ping_seconds(),
                    },
                )
            elif url.path == "/api/cache":
                from rc import cache

                self._json(200, cache.stats())
            elif url.path == "/api/search":
                self._search(qs)
            else:
                self._json(404, {"error": "not found"})

        def do_POST(self):  # noqa: N802
            url = urllib.parse.urlparse(self.path)
            if not self._host_ok():
                return self._json(403, {"error": "unexpected Host header"})
            origin = self.headers.get("Origin")
            if origin and urllib.parse.urlparse(origin).netloc != self.headers.get("Host", ""):
                return self._json(403, {"error": "cross-origin request refused"})
            if url.path == "/api/cache/clear":
                from rc import cache

                return self._json(200, {"cleared": cache.clear()})
            self._json(404, {"error": "not found"})

        def _search(self, qs):
            from rc import agent, arxiv, llm, pipeline

            q = " ".join((qs.get("q", [""])[0]).split())
            cats = qs.get("cats", [""])[0]
            try:
                n = min(50, max(5, int(qs.get("n", ["15"])[0])))
            except ValueError:
                n = 15
            mode = qs.get("mode", ["auto"])[0]  # auto | agent | quick
            use_agent = llm.enabled() and mode in ("auto", "agent")
            if not 2 <= len(q) <= 200:
                return self._json(400, {"error": "Enter a topic between 2 and 200 characters."})
            if not CATS_OK.match(cats):
                return self._json(400, {"error": "Categories may contain letters, numbers, dots, commas and spaces only."})
            try:
                since = min(120, max(0, int(qs.get("since", ["0"])[0] or 0)))
            except ValueError:
                return self._json(400, {"error": "since must be a whole number of months, 0-120."})

            self.send_response(200)
            self.send_header("Content-Type", "text/event-stream; charset=utf-8")
            self.send_header("Cache-Control", "no-cache")
            self.send_header("X-Accel-Buffering", "no")
            self.end_headers()

            def emit(event: str, data) -> bool:
                return _write_sse(self.wfile, event, data)  # False: client went away, stop working

            # Produce in a worker thread and write from this one, so the connection can be
            # kept alive with a comment while arXiv's 3 s gap and slow model turns run.
            import queue
            import threading

            items: queue.Queue = queue.Queue()
            end = object()

            def produce():
                try:
                    stream = (agent.run(q, n, cats, since) if use_agent
                              else pipeline.run(q, n, cats, since_months=since))
                    for ev in stream:
                        items.put(ev)
                except arxiv.ArxivError as e:
                    items.put(("error", {"msg": str(e)}))
                except Exception as e:  # noqa: BLE001
                    sys.stderr.write(f"search failed: {e!r}\n")
                    items.put(("error", {"msg": "Something went wrong while searching. Check the server log."}))
                finally:
                    items.put(end)

            threading.Thread(target=produce, daemon=True).start()
            ping = _ping_seconds()
            while True:
                try:
                    item = items.get(timeout=ping)
                except queue.Empty:
                    if not _write_comment(self.wfile):
                        return  # client went away
                    continue
                if item is end:
                    return
                event, data = item
                if not emit(event, data):
                    return

    _handler = Handler
    return Handler


def make_server(host: str, port: int):
    """Create the threaded HTTP server. Loads http.server and the app stack here, not at import."""
    from http.server import ThreadingHTTPServer

    srv = ThreadingHTTPServer((host, port), _handler_class())
    srv.daemon_threads = True
    return srv


def main():
    import argparse

    from rc import embed, llm

    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--host", default=os.environ.get("RC_HOST", "127.0.0.1"))
    ap.add_argument("--port", type=int, default=int(os.environ.get("RC_PORT", "8765")))
    a = ap.parse_args()
    srv = make_server(a.host, a.port)
    mode = "OFFLINE demo data" if os.environ.get("RC_OFFLINE") == "1" else "live arXiv"
    print(
        f"Arxie on http://{a.host}:{a.port}  ({mode}; "
        f"LLM {'on' if llm.enabled() else 'off'}, embeddings {'on' if embed.enabled() else 'off'})"
    )
    try:
        srv.serve_forever()
    except KeyboardInterrupt:
        print("\nbye")


if __name__ == "__main__":
    main()
