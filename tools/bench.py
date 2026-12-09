"""Performance gate: cold start, offline search latency, page weight.

Targets: offline search end-to-end < 50 ms (p95), page < 64 KB, cold start < 200 ms.
Offline mode, no network, no LLM. The page is one file with all CSS and JS inline, so the
budget leaves room for normal edits instead of tightening around today's byte count.

Run: python tools/bench.py [--runs 200]
Exit code 0 = all targets met, 1 = a regression.
"""
from __future__ import annotations

import argparse
import os
import statistics
import subprocess
import sys
import time

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)

os.environ["RC_OFFLINE"] = "1"
os.environ.setdefault("RC_CACHE", os.path.join(ROOT, ".cache", "bench.sqlite"))

from rc import pipeline  # noqa: E402

QUERY = "retrieval-augmented generation"
PAGE = os.path.join(ROOT, "static", "index.html")
LIMITS = {"search_p95_ms": 50.0, "cold_start_ms": 200.0, "page_kb": 64.0}


def percentile(xs: list[float], p: float) -> float:
    ordered = sorted(xs)
    return ordered[min(len(ordered) - 1, int(round(p * (len(ordered) - 1))))]


def cold_start_ms() -> float:
    code = "import server"
    env = {**os.environ, "RC_OFFLINE": "1", "RC_CACHE": os.path.join(ROOT, ".cache", "bench.sqlite")}
    t0 = time.perf_counter()
    subprocess.run([sys.executable, "-c", code], cwd=ROOT, env=env, check=True, capture_output=True)
    return (time.perf_counter() - t0) * 1000


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--runs", type=int, default=200)
    args = ap.parse_args()

    times = []
    papers = 0
    for _ in range(args.runs):
        t0 = time.perf_counter()
        events = list(pipeline.run(QUERY, 15))
        times.append((time.perf_counter() - t0) * 1000)
        papers = len(dict(events)["papers"]["papers"])

    page_kb = os.path.getsize(PAGE) / 1024
    cold = [cold_start_ms() for _ in range(5)]
    p50, p95 = statistics.median(times), percentile(times, 0.95)
    checks = [
        ("offline search p50", p50, LIMITS["search_p95_ms"], "ms"),
        ("offline search p95", p95, LIMITS["search_p95_ms"], "ms"),
        ("cold start (best of 5)", min(cold), LIMITS["cold_start_ms"], "ms"),
        ("page weight", page_kb, LIMITS["page_kb"], "KB"),
    ]
    print(f"offline pipeline.run({QUERY!r}, 15) x {args.runs}: {papers} papers per run\n")
    failed = False
    for name, value, limit, unit in checks:
        ok = value <= limit
        failed |= not ok
        print(f"  {'PASS' if ok else 'FAIL'}  {name:24s} {value:8.2f} {unit:3s}  (limit {limit:g} {unit})")
    print(f"\nRESULT: {'FAIL' if failed else 'PASS'}")
    return 1 if failed else 0


if __name__ == "__main__":
    raise SystemExit(main())
