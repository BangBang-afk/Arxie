"""Evaluate clustering quality on the synthetic demo fixture (offline, no network, no LLM).

The demo papers are hand-written by tools/make_demo_fixture.py, so we know the intended theme of
each one. Purity = for each cluster, the share of its papers that belong to the cluster's majority
theme, averaged over all papers. We also check that labels are informative (not built from generic
words) and that off-topic papers are flagged as weak matches.

Run: python tools/eval_clusters.py
Exit code 0 = all checks pass, 1 = something regressed.
"""
from __future__ import annotations

import os
import sys
import tempfile

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)

os.environ["RC_OFFLINE"] = "1"
os.environ.setdefault("RC_CACHE", os.path.join(tempfile.mkdtemp(prefix="rc_eval_"), "cache.sqlite"))

from rc import arxiv, pipeline  # noqa: E402
from rc.cluster import LABEL_BAN  # noqa: E402

FIXTURE = os.path.join(ROOT, "fixtures", "demo_atom.xml")
QUERY = "retrieval-augmented generation"
TARGET_PURITY = 0.8

# Ground truth from tools/make_demo_fixture.py. Update both files together.
THEMES = {
    "9999.00001": "dense retrieval",
    "9999.00002": "dense retrieval",
    "9999.00003": "dense retrieval",
    "9999.00004": "self-correcting RAG",
    "9999.00005": "self-correcting RAG",
    "9999.00006": "self-correcting RAG",
    "9999.00007": "graph / hierarchical",
    "9999.00008": "graph / hierarchical",
    "9999.00009": "graph / hierarchical",
    "9999.00010": "evaluation",
    "9999.00011": "evaluation",
    "9999.00012": "off-topic",
    "9999.00013": "off-topic",
}
GENERIC_WORDS = {"question", "questions", "document", "documents", "time", "whether", "answer", "answers", "paper", "papers"}


def load_papers() -> list[dict]:
    with open(FIXTURE, encoding="utf-8") as f:
        return arxiv.parse(f.read())


def purity(groups: dict[int, list[str]]) -> float:
    total = 0
    for ids in groups.values():
        counts: dict[str, int] = {}
        for pid in ids:
            theme = THEMES[pid]
            counts[theme] = counts.get(theme, 0) + 1
        total += max(counts.values())
    return total / sum(len(ids) for ids in groups.values()) if groups else 0.0


def check(payload: dict, expect_weak: bool) -> list[str]:
    problems = []
    papers = payload["papers"]
    clusters = payload["clusters"]
    if not papers:
        return ["no papers returned"]

    groups: dict[int, list[str]] = {}
    for p in papers:
        groups.setdefault(p["cluster"], []).append(p["id"])

    p = purity(groups)
    print(f"  papers={len(papers)} clusters={len(clusters)} purity={p:.3f} (target >= {TARGET_PURITY})")
    for c in clusters:
        ids = groups.get(c["id"], [])
        themes = sorted({THEMES[i] for i in ids})
        print(f"    [{c['id']}] {c['label']!r}  n={c['size']}  themes={', '.join(themes)}")
    if p < TARGET_PURITY:
        problems.append(f"purity {p:.3f} < {TARGET_PURITY}")

    labels = [c["label"] for c in clusters]
    for c in clusters:
        label = c["label"].strip()
        if not label or label.lower().startswith("theme "):
            problems.append(f"cluster {c['id']} has no informative label: {label!r}")
        words = [w.strip("· ") for w in label.lower().replace("·", " ").split()]
        if words and all(w in GENERIC_WORDS or w in LABEL_BAN for w in words):
            problems.append(f"cluster {c['id']} label is generic: {label!r}")
        if len(label) > 48:
            problems.append(f"cluster {c['id']} label is too long: {label!r}")
    if len(set(labels)) != len(labels):
        problems.append(f"duplicate cluster labels: {labels!r}")

    weak = {p["id"] for p in papers if p.get("weak")}
    if expect_weak:
        expected = {pid for pid, theme in THEMES.items() if theme == "off-topic"}
        if weak != expected:
            problems.append(f"weak papers {sorted(weak)} != expected off-topic {sorted(expected)}")
        if any(p["id"] not in weak for p in papers):
            pass
    else:
        if weak:
            problems.append(f"unexpected weak papers: {sorted(weak)}")
    return problems


def main() -> int:
    papers = load_papers()
    print("Demo clustering evaluation (synthetic [Demo] papers, offline)\n")
    failed = False
    for n, expect_weak in ((10, False), (15, True)):
        print(f"n={n}")
        payload, _ = pipeline.analyze(QUERY, papers, n, "demo")
        for problem in check(payload, expect_weak):
            failed = True
            print(f"    FAIL: {problem}")
        print()
    print("RESULT:", "FAIL" if failed else "PASS")
    return 1 if failed else 0


if __name__ == "__main__":
    raise SystemExit(main())
