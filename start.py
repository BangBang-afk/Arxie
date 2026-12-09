#!/usr/bin/env python3
"""Start Arxie with one command: no install, no environment variables required.

    python start.py            live arXiv search, opens http://127.0.0.1:8765
    python start.py --offline  synthetic demo papers, works without a network
    python start.py --no-open  do not open a browser

If the default port is busy the next free one is used. Ctrl+C stops the server.
"""
from __future__ import annotations

import argparse
import errno
import os
import sys
import threading
import time
import webbrowser


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    ap = argparse.ArgumentParser(
        description=__doc__,
        formatter_class=argparse.RawDescriptionHelpFormatter,
    )
    ap.add_argument("--offline", action="store_true", help="use synthetic [Demo] papers; no network")
    ap.add_argument("--host", default=os.environ.get("RC_HOST", "127.0.0.1"),
                    help="bind address (default: RC_HOST or 127.0.0.1)")
    ap.add_argument("--port", type=int, default=None,
                    help="HTTP port (default: RC_PORT or 8765; next free port if busy)")
    ap.add_argument("--no-open", action="store_true", help="do not open a browser window")
    return ap.parse_args(argv)


def browser_url(host: str, port: int) -> str:
    """The address a browser can open: a wildcard bind is reached through loopback."""
    name = "127.0.0.1" if host in ("0.0.0.0", "::", "") else host
    return f"http://{name}:{port}"


def _open_when_ready(url: str) -> None:
    time.sleep(0.6)  # let serve_forever start accepting before the browser asks
    try:
        webbrowser.open(url)
    except Exception:  # noqa: BLE001 - a missing browser must never stop the app
        pass


def main(argv: list[str] | None = None) -> int:
    if sys.version_info < (3, 10):
        print("Arxie needs Python 3.10 or newer. You are running "
              f"{sys.version.split()[0]}. Get it from https://www.python.org/downloads/",
              file=sys.stderr)
        return 1
    import server  # loads .env first, so RC_HOST/RC_PORT reach the defaults below
    args = parse_args(argv)
    if args.offline:
        os.environ["RC_OFFLINE"] = "1"

    base_port = args.port or int(os.environ.get("RC_PORT", "8765"))
    ports = [base_port] if args.port is not None else range(base_port, base_port + 10)
    srv = None
    for port in ports:
        try:
            srv = server.make_server(args.host, port)
            break
        except OSError as exc:
            if exc.errno != errno.EADDRINUSE:
                raise
            continue
    if srv is None:
        if args.port is not None:
            print(f"Port {base_port} is busy. Try --port {base_port + 1}.",
                  file=sys.stderr)
        else:
            print(f"Ports {base_port}-{base_port + 9} are busy. Try --port 9000.",
                  file=sys.stderr)
        return 1

    port = srv.server_port
    url = browser_url(args.host, port)
    mode = "offline demo" if os.environ.get("RC_OFFLINE") == "1" else "live arXiv"
    print(f"Arxie is running at {url}  ({mode})", flush=True)
    print("Open that address if your browser did not open. Press Ctrl+C to stop.")
    if os.environ.get("RC_OFFLINE") != "1":
        print("No network? Stop with Ctrl+C, then run: python start.py --offline")
    if not args.no_open and os.environ.get("RC_NO_OPEN") != "1":
        threading.Thread(target=_open_when_ready, args=(url,), daemon=True).start()

    try:
        srv.serve_forever()
    except KeyboardInterrupt:
        print("\nbye")
    finally:
        srv.server_close()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
