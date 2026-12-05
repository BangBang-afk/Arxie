"""Live arXiv smoke test: five topics, twice, checking politeness, caching and result quality.

Needs real internet and writes to the normal SQLite cache (24 h TTL), so the second pass should be
served from cache. Never run in unit tests; they use RC_OFFLINE=1 and a temp cache.

Run: python tools/smoke_live.py [--n 10]
"""
from __future__ import annotations

import argparse
import os
import sys
import time

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)

from rc import arxiv  # noqa: E402

TOPICS = [
    "diffusion models",
    "mixture of experts",
    "LLM agents",
    "RLHF",
    "retrieval-augmented generation",
]


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--n", type=int, default=10, help="papers requested per topic (default 10)")
    args = ap.parse_args()

    if os.environ.get("RC_OFFLINE") == "1":
        print("RC_OFFLINE=1 is set; unset it to run the live smoke test.")
        return 2
    print(f"cache: {os.environ.get('RC_CACHE') or 'default (.cache/rc-cache.sqlite)'}")
    print(f"requesting {args.n} papers for {len(TOPICS)} topics, then repeating from cache\n")
    failures = []
    prev_call: float | None = None

    for q in TOPICS:
        t0 = time.perf_counter()
        try:
            papers, source = arxiv.search(q, args.n)
        except arxiv.ArxivError as e:
            failures.append(f"{q!r}: {e}")
            print(f"{q!r:38s} ERROR {e}")
            continue
        ms = (time.perf_counter() - t0) * 1000
        gap = arxiv._last_call - prev_call if prev_call is not None else None
        prev_call = arxiv._last_call
        ids_ok = all(not p["id"].endswith(tuple(f"v{i}" for i in range(10))) for p in papers)
        meta_ok = all(p["title"] and p["abstract"] and p["pdf"].startswith("http") for p in papers)
        print(f"{q!r:38s} {len(papers):3d} papers  {source:5s}  {ms:6.0f} ms")
        print(f"{'':38s} request gap: {gap:.2f}s" if gap is not None else f"{'':38s} first request")
        for p in papers[:3]:
            print(f"{'':38s} - {p['id']}  {p['title'][:80]}")
        if len(papers) < args.n:
            failures.append(f"{q!r}: only {len(papers)} papers (wanted {args.n})")
        if not ids_ok or not meta_ok:
            failures.append(f"{q!r}: missing title/abstract/pdf or versioned id")
        if gap is not None and gap < arxiv.MIN_GAP - 0.1:
            failures.append(f"{q!r}: requests only {gap:.2f}s apart (minimum {arxiv.MIN_GAP}s)")
        print()

    print("Second pass (should be cache-only and fast)")
    for q in TOPICS:
        t0 = time.perf_counter()
        papers, source = arxiv.search(q, args.n)
        ms = (time.perf_counter() - t0) * 1000
        print(f"{q!r:38s} {len(papers):3d} papers  {source:5s}  {ms:6.1f} ms")
        if source != "cache":
            failures.append(f"{q!r}: second pass source was {source!r}, expected 'cache'")
        if ms > 50:
            failures.append(f"{q!r}: cached search took {ms:.1f} ms (target < 50 ms)")
        for p in papers:
            if not (p["title"] and p["abstract"] and p["pdf"]):
                failures.append(f"{q!r}: incomplete paper {p.get('id')}")

    print()
    if failures:
        for f in failures:
            print("FAIL:", f)
        return 1
    print(f"PASS: {len(TOPICS)} topics, >= {args.n} papers each, >= {arxiv.MIN_GAP:.0f}s apart, cache < 50 ms")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
