"""Instant, free, offline summaries: split the abstract into Problem / Method / Results / Why-it-matters
using sentence cues, and pull out benchmarks and headline numbers. No model, no network, a few ms per paper.
An LLM can replace these afterwards (see llm.py / pipeline.py) but the app is fully usable without one."""
from __future__ import annotations

import re

from .text import clip

_ABBR = re.compile(r"\b(e\.g|i\.e|et al|vs|Fig|approx|cf|resp)\.", re.I)

CUES = {
    "problem": (
        r"\b(however|despite|challeng\w*|limitation\w*|struggle\w*|fail\w*|lack\w*|remain\w*|"
        r"suffer\w*|bottleneck\w*|difficult\w*|existing|current|prior|often|typically|but)\b"
    ),
    "method": (
        r"\b(we (propose|introduce|present|develop|design|build|train|study|devise)|this (paper|work) "
        r"(propose|introduce|present)s?|novel|framework|architecture|pipeline|our (approach|method|model|system))\b"
    ),
    "results": (
        r"(\boutperform\w*|\bachiev\w*|\bimprov\w*|\bstate-of-the-art|\bsota\b|\bexperiment\w*|\bevaluat\w*|"
        r"\bbenchmark\w*|\bresults? (show|demonstrate|indicate)|\bgains?\b|\breduc\w*|\d+(\.\d+)?\s?(%|x|×))"
    ),
    "why": (
        r"\b(enable\w*|practical|future|release\w*|open-source\w*|code|available|applications?|"
        r"towards?|paves?|opens?|implications?|deploy\w*|real-world|useful|facilitat\w*)\b"
    ),
}
_NUM = re.compile(r"[+\-]?\d+(?:\.\d+)?\s?(?:%|x\b|×|points?\b|pp\b|percentage points?)", re.I)
_TIMES = re.compile(r"\b(?:\d+(?:\.\d+)?|two|three|four|five|ten)\s+times\b", re.I)

BENCHMARKS = (
    "MMLU GSM8K HumanEval MBPP HotpotQA TriviaQA SQuAD MS MARCO BEIR ImageNet COCO CIFAR-10 CIFAR-100 GLUE "
    "SuperGLUE HellaSwag TruthfulQA SWE-bench MT-Bench LongBench RULER 2WikiMultiHopQA MuSiQue StrategyQA "
    "FEVER KILT BBH ARC WinoGrande PIQA OpenBookQA GPQA AIME MATH-500 LiveCodeBench Natural Questions "
    "WebQuestions ELI5 NarrativeQA QuALITY MultiFieldQA RAGAS ARES TREC-DL LoTTE CASP14 ScanNet Cityscapes "
    "KITTI nuScenes ADE20K LibriSpeech"
).replace("MS MARCO", "MS_MARCO").replace("Natural Questions", "Natural_Questions").split()
_BENCH_RE = re.compile(r"(?<![\w-])(" + "|".join(re.escape(b).replace("_", r"[ _]") for b in BENCHMARKS) + r")(?![\w])")


def sentences(text: str) -> list[str]:
    t = _ABBR.sub(lambda m: m.group(0).replace(".", "§"), " ".join(text.split()))
    parts = re.split(r"(?<=[.!?])\s+(?=[A-Z0-9(\[\"“])", t)
    return [p.replace("§", ".").strip() for p in parts if len(p.strip()) > 20]


def _score(sent: str, kind: str, pos: float) -> float:
    s = len(re.findall(CUES[kind], sent, re.I))
    if kind == "problem":
        s += 0.8 * (1 - pos)  # problems are stated early
    elif kind == "results":
        s += 0.8 * pos + (0.5 if _NUM.search(sent) else 0)
    elif kind == "why":
        s += 0.8 * pos
    return s


def benchmarks(text: str) -> list[str]:
    found = []
    for m in _BENCH_RE.finditer(text):
        name = m.group(1).replace("_", " ")
        if name not in found:
            found.append(name)
    return found[:6]


def highlights(text: str) -> list[str]:
    out = []
    for m in list(_NUM.finditer(text)) + list(_TIMES.finditer(text)):
        v = " ".join(m.group(0).split())
        if v not in out:
            out.append(v)
    return out[:4]


def heuristic(p: dict) -> dict:
    sents = sentences(p["abstract"])
    n = len(sents)
    if n == 0:
        return {"tldr": clip(p["abstract"], 200), "mode": "heuristic"}
    used: set[int] = set()

    def best(kind: str, min_score: float = 0.9):
        cands = [
            (_score(s, kind, i / max(1, n - 1)), -i, i) for i, s in enumerate(sents) if i not in used
        ]
        if not cands:
            return None
        sc, _, i = max(cands)
        if sc < min_score:
            return None
        used.add(i)
        return sents[i]

    method = best("method", 1.0)
    results = best("results", 1.0)
    problem = best("problem") or (sents[0] if 0 not in used and method != sents[0] else None)
    if problem and problem in sents:
        used.add(sents.index(problem))
    why = best("why")
    if why is None and n > 2 and (n - 1) not in used:
        why = sents[-1]
    tldr = method or problem or sents[0]
    out = {
        "tldr": clip(tldr, 220),
        "problem": clip(problem, 320) if problem else None,
        "method": clip(method, 320) if method else None,
        "results": clip(results, 320) if results else None,
        "why": clip(why, 320) if why else None,
        "benchmarks": benchmarks(p["abstract"]),
        "highlights": highlights(p["abstract"]),
        "mode": "heuristic",
    }
    return {k: v for k, v in out.items() if v not in (None, [], "")}
