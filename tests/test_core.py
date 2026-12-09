"""Offline tests for the non-agent modules and the HTTP server.

No network, no LLM: RC_OFFLINE=1, a throw-away RC_CACHE, and a local mock LLM server where needed.
Run with: python -m unittest discover -s tests -v
"""
import json
import os
import re
import sys
import tempfile
import threading
import time
import unittest
import urllib.error
import urllib.request
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from unittest import mock

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)

from rc import arxiv, cache, cluster, pipeline, rank, summarize  # noqa: E402
from rc import agent as agent_mod  # noqa: E402
from rc import llm  # noqa: E402
from rc import verify  # noqa: E402
from rc.text import tokens  # noqa: E402

FIXTURE = os.path.join(ROOT, "fixtures", "demo_atom.xml")
QUERY = "retrieval-augmented generation"
ENV_KEYS = (
    "RC_OFFLINE", "RC_CACHE", "RC_LLM_URL", "RC_LLM_MODEL", "RC_LLM_KEY",
    "RC_LLM_WORKERS", "RC_LLM_JSON_MODE", "RC_AGENT_STEPS", "RC_EMBED_URL", "RC_EMBED_MODEL",
    "RC_ENV_FILE", "RC_ARXIV_URL", "RC_SSE_PING",
)


def fixture_text() -> str:
    with open(FIXTURE, encoding="utf-8") as f:
        return f.read()


def fixture_papers() -> list[dict]:
    return arxiv.parse(fixture_text())


def parse_sse(raw: bytes) -> list[tuple[str, dict]]:
    events = []
    for block in raw.decode("utf-8").split("\n\n"):
        name, data = None, []
        for line in block.splitlines():
            if line.startswith("event: "):
                name = line[len("event: "):]
            elif line.startswith("data: "):
                data.append(line[len("data: "):])
        if name:
            events.append((name, json.loads("\n".join(data))))
    return events


class Base(unittest.TestCase):
    """Isolate env + cache so tests never touch the network, a real model or each other's state."""

    def setUp(self):
        self._saved = {k: os.environ.get(k) for k in ENV_KEYS}
        for k in ENV_KEYS:
            os.environ.pop(k, None)
        self.tmp = tempfile.mkdtemp(prefix="rc_core_")
        os.environ["RC_OFFLINE"] = "1"
        os.environ["RC_CACHE"] = os.path.join(self.tmp, "cache.sqlite")
        # a developer's own .env must never decide a test's mode or endpoint
        os.environ["RC_ENV_FILE"] = os.path.join(self.tmp, "no-such.env")
        self.addCleanup(self._restore)

    def _restore(self):
        for k, v in self._saved.items():
            if v is None:
                os.environ.pop(k, None)
            else:
                os.environ[k] = v


class ArxivParseTest(Base):
    def test_fixture_parses_13_papers(self):
        papers = fixture_papers()
        self.assertEqual(len(papers), 13)
        first = papers[0]
        self.assertEqual(first["id"], "9999.00001")  # version suffix stripped
        self.assertTrue(first["pdf"].startswith("http"))
        self.assertEqual(first["url"], "https://arxiv.org/abs/9999.00001")
        self.assertIn("cs.IR", first["categories"])
        self.assertEqual(first["primary"], "cs.IR")
        self.assertTrue(all(p["title"].startswith("[Demo]") for p in papers))
        self.assertTrue(all(re.fullmatch(r"\d+\.\d+", p["id"]) for p in papers))

    def test_error_entry_and_empty_feed_are_ignored(self):
        err = (
            '<feed xmlns="http://www.w3.org/2005/Atom"><entry>'
            "<id>http://arxiv.org/api/errors#too_many_requests</id>"
            "<title>Error</title><summary>Rate exceeded</summary></entry></feed>"
        )
        self.assertEqual(arxiv.parse(err), [])
        self.assertEqual(arxiv.parse('<feed xmlns="http://www.w3.org/2005/Atom"></feed>'), [])

    def test_unicode_and_latex_titles_survive(self):
        feed = (
            '<feed xmlns="http://www.w3.org/2005/Atom"><entry>'
            '<id>http://arxiv.org/abs/2401.00001v2</id>'
            "<title>  On  $\\alpha$-stable   Routing — naïve approach  </title>"
            "</entry></feed>"
        )
        papers = arxiv.parse(feed)
        self.assertEqual(len(papers), 1)
        self.assertEqual(papers[0]["id"], "2401.00001")
        self.assertEqual(papers[0]["title"], "On $\\alpha$-stable Routing — naïve approach")


class ArxivQueryTest(Base):
    def test_and_query_drops_stopwords(self):
        self.assertEqual(
            arxiv.build_query("the retrieval augmented generation"),
            "(all:retrieval AND all:augmented AND all:generation)",
        )

    def test_or_mode_and_categories(self):
        self.assertEqual(
            arxiv.build_query("retrieval augmented", "cs.LG, cs.CL", "or"),
            "(all:retrieval OR all:augmented) AND (cat:cs.LG OR cat:cs.CL)",
        )

    def test_injection_cannot_break_the_expression(self):
        shape = re.compile(
            r"^\(all:[A-Za-z0-9]+(?: (?:AND|OR) all:[A-Za-z0-9]+)*\)"
            r"(?: AND \(cat:[A-Za-z0-9.\-]+(?: OR cat:[A-Za-z0-9.\-]+)*\))?$"
        )
        for nasty in ['retrieval") OR (all:*', "rag: OR cat:*", "$(rm -rf /)", "a AND b OR c"]:
            expr = arxiv.build_query(nasty, "", "and")
            self.assertRegex(expr, shape, msg=nasty)
            self.assertNotIn('"', expr)
            self.assertNotIn("*", expr)


class RankTest(Base):
    def test_off_topic_papers_rank_last(self):
        papers = fixture_papers()
        scores, order = rank.rank(QUERY, papers)
        self.assertEqual(len(order), len(papers))
        last_three = {papers[i]["id"] for i in order[-3:]}
        # 9999.00012 (protein structure) and 9999.00013 (segmentation) are off-topic for RAG
        self.assertIn("9999.00012", last_three)
        self.assertIn("9999.00013", last_three)
        self.assertTrue(all(0.0 <= s <= 1.0 for s in scores))

    def test_relevant_paper_is_top(self):
        papers = fixture_papers()
        _, order = rank.rank(QUERY, papers)
        self.assertEqual(papers[order[0]]["id"], "9999.00004")  # self-reflective RAG

    def test_retriever_matches_retrieval_after_stemming(self):
        papers = fixture_papers()
        scores, _ = rank.rank(QUERY, papers)
        by_id = {p["id"]: s for p, s in zip(papers, scores)}
        # "Distilling Cross-Encoders into Compact Dense Retrievers" only matches via the stem.
        self.assertGreater(by_id["9999.00003"], 0)


class RankWhyTest(Base):
    def test_reasons_name_the_matched_query_words(self):
        papers = fixture_papers()
        _, order, reasons = rank.rank_detailed(QUERY, papers)
        self.assertEqual(len(reasons), len(papers))
        top = reasons[order[0]]
        self.assertIn("retrieval", top["terms"])
        self.assertIn("augmented", top["terms"])
        for r in reasons:
            self.assertLessEqual(len(r["terms"]), 6)
            self.assertTrue(0.0 <= r["lex"] <= 1.0)
            self.assertTrue(0.0 <= r["cos"] <= 1.0)
            self.assertTrue(0.0 <= r["phrase"] <= 1.0)
        off = next(r for p, r in zip(papers, reasons) if p["id"] == "9999.00013")
        self.assertEqual(off["terms"], [])

    def test_detailed_ranking_matches_the_plain_ranking(self):
        papers = fixture_papers()
        plain, plain_order = rank.rank(QUERY, papers)
        detailed, detailed_order, _ = rank.rank_detailed(QUERY, papers)
        self.assertEqual(plain_order, detailed_order)
        self.assertEqual([round(x, 6) for x in plain], [round(x, 6) for x in detailed])

    def test_reasons_reach_the_payload(self):
        payload, _ = pipeline.analyze(QUERY, fixture_papers(), 10, "demo")
        self.assertTrue(all("why" in p for p in payload["papers"]))
        self.assertIn("retrieval", payload["papers"][0]["why"]["terms"])


class LLMCacheTest(Base):
    def batch(self, abstract="It improves accuracy by 8.2%."):
        return [{"id": "2401.00001", "title": "T", "abstract": abstract}]

    def fake_summary(self):
        return {"papers": [{"id": "2401.00001", "tldr": "ok", "method": "m"}]}

    def test_summary_is_cached_per_paper(self):
        with mock.patch.object(llm, "chat_json", return_value=self.fake_summary()) as call:
            first = llm.summarize_batch(self.batch())
            second = llm.summarize_batch(self.batch())
        self.assertEqual(first, second)
        self.assertEqual(call.call_count, 1)
        self.assertEqual(second["2401.00001"]["mode"], "llm")

    def test_changed_abstract_or_model_refetches(self):
        with mock.patch.object(llm, "chat_json", return_value=self.fake_summary()) as call:
            llm.summarize_batch(self.batch())
            llm.summarize_batch(self.batch("Different text, 8.2%."))
            os.environ["RC_LLM_MODEL"] = "another-model"
            llm.summarize_batch(self.batch())
        self.assertEqual(call.call_count, 3)

    def test_brief_is_cached_for_the_same_items(self):
        items = [{"n": 1, "title": "T", "tldr": "d", "theme": "x"}]
        fake = {"consensus": ["a"], "tensions": [], "gaps": ["c"]}
        with mock.patch.object(llm, "chat_json", return_value=fake) as call:
            first = llm.synthesize(items)
            second = llm.synthesize(list(items))
        self.assertEqual(first, second)
        self.assertEqual(call.call_count, 1)

    def test_changed_items_refetch_the_brief(self):
        items = [{"n": 1, "title": "T", "tldr": "d", "theme": "x"}]
        fake = {"consensus": ["a"], "tensions": [], "gaps": []}
        with mock.patch.object(llm, "chat_json", return_value=fake) as call:
            llm.synthesize(items)
            llm.synthesize([{**items[0], "tldr": "new text"}])
        self.assertEqual(call.call_count, 2)

    def test_empty_model_reply_is_not_cached(self):
        with mock.patch.object(llm, "chat_json", return_value={"papers": []}) as call:
            llm.summarize_batch(self.batch())
            llm.summarize_batch(self.batch())
        self.assertEqual(call.call_count, 2)


class PipelineFloorTest(Base):
    def test_exact_fill_has_no_weak_matches(self):
        payload, _ = pipeline.analyze(QUERY, fixture_papers(), 10, "demo")
        self.assertEqual(len(payload["papers"]), 10)
        self.assertFalse(any(p.get("weak") for p in payload["papers"]))

    def test_filling_beyond_matches_flags_weak_papers(self):
        payload, _ = pipeline.analyze(QUERY, fixture_papers(), 15, "demo")
        self.assertEqual(len(payload["papers"]), 13)
        weak = {p["id"] for p in payload["papers"] if p.get("weak")}
        self.assertEqual(weak, {"9999.00012", "9999.00013"})
        self.assertTrue(all(p["cluster"] < len(payload["clusters"]) for p in payload["papers"]))


class ClusterTest(Base):
    def setUp(self):
        super().setUp()
        papers = fixture_papers()
        _, order = rank.rank(QUERY, papers)
        self.top = [papers[i] for i in order[:10]]
        self.docs = [rank.doc_tokens(p) for p in self.top]
        self.texts = [p["title"] + " " + p["abstract"] for p in self.top]

    def build(self):
        return cluster.build(self.texts, self.docs, frozenset(tokens(QUERY)))

    def test_choose_k_scales_then_caps(self):
        self.assertEqual(cluster.choose_k(3), 1)
        self.assertEqual(cluster.choose_k(10), 7)
        self.assertEqual(cluster.choose_k(13), 9)
        self.assertEqual(cluster.choose_k(100), cluster.MAX_K)

    def test_shape_bounds_and_finite_coords(self):
        clusters, assign, coords = self.build()
        self.assertTrue(1 <= len(clusters) <= 7)
        self.assertLessEqual(len(clusters), 7)
        self.assertEqual([c["id"] for c in clusters], list(range(len(clusters))))
        self.assertEqual(len(assign), len(self.top))
        self.assertEqual(len(coords), len(self.top))
        self.assertTrue(all(0.0 <= x <= 1.0 and 0.0 <= y <= 1.0 for x, y in coords))
        self.assertEqual(sum(c["size"] for c in clusters), len(self.top))
        self.assertTrue(all(c["label"].strip() for c in clusters))

    def test_deterministic(self):
        a = self.build()
        b = self.build()
        self.assertEqual(a[0], b[0])
        self.assertEqual(a[1], b[1])
        self.assertEqual(a[2], b[2])


class SummarizeTest(Base):
    def test_heuristic_finds_sections_benchmarks_and_numbers(self):
        paper = fixture_papers()[0]  # contrastive dense retrieval on Natural Questions / TriviaQA
        h = summarize.heuristic(paper)
        self.assertEqual(h["mode"], "heuristic")
        self.assertIn("Natural Questions", h["benchmarks"])
        self.assertIn("TriviaQA", h["benchmarks"])
        self.assertIn("9.4%", h["highlights"])
        for key in ("problem", "method", "results", "why"):
            self.assertTrue(h.get(key), msg=f"missing {key}")

    def test_off_topic_paper_still_summarises(self):
        paper = next(p for p in fixture_papers() if p["id"] == "9999.00013")
        h = summarize.heuristic(paper)
        self.assertTrue(h["tldr"])
        self.assertIn("Cityscapes", h["benchmarks"])


class MockLLM(BaseHTTPRequestHandler):
    """OpenAI-shaped mock. Branches on the system prompt task marker, like the real client."""

    mode = "ok"  # ok | bad_summaries | bad_synthesis
    content_type_seen = []

    def log_message(self, *a):
        pass

    def do_POST(self):
        body = json.loads(self.rfile.read(int(self.headers["Content-Length"])))
        self.content_type_seen.append(self.headers.get("Content-Type"))
        system = body["messages"][0]["content"]
        if system.startswith("TASK=synthesis"):
            if self.mode == "bad_synthesis":
                content = "not json"
            elif self.mode == "numbers":
                content = json.dumps({"consensus": ["It improves accuracy by 99.9% [#1]"], "tensions": [], "gaps": []})
            else:
                content = json.dumps({"consensus": ["C1"], "tensions": [], "gaps": ["G1"]})
        else:
            papers = json.loads(body["messages"][1]["content"])["papers"]
            if self.mode == "bad_summaries":
                content = "this is not json"
            else:
                content = json.dumps({"papers": [
                    {"id": p["id"], "tldr": "LLM tldr " + p["id"], "method": "m", "benchmarks": ["BEIR"]}
                    for p in papers
                ]})
        out = json.dumps({"choices": [{"message": {"role": "assistant", "content": content}}]}).encode()
        self.send_response(200)
        self.send_header("Content-Type", "application/json")
        self.send_header("Content-Length", str(len(out)))
        self.end_headers()
        self.wfile.write(out)


class PipelineLLMTest(Base):
    @classmethod
    def setUpClass(cls):
        cls.srv = ThreadingHTTPServer(("127.0.0.1", 0), MockLLM)
        threading.Thread(target=cls.srv.serve_forever, daemon=True).start()

    @classmethod
    def tearDownClass(cls):
        cls.srv.shutdown()
        cls.srv.server_close()

    def setUp(self):
        super().setUp()
        os.environ["RC_LLM_URL"] = f"http://127.0.0.1:{self.srv.server_port}"
        os.environ["RC_LLM_MODEL"] = "mock"
        os.environ["RC_LLM_WORKERS"] = "2"
        MockLLM.mode = "ok"
        MockLLM.content_type_seen = []
        self.addCleanup(setattr, MockLLM, "mode", "ok")

    def test_pipeline_streams_papers_then_summaries_then_synthesis(self):
        events = list(pipeline.run(QUERY, 10))
        names = [e for e, _ in events]
        self.assertEqual(names[0], "papers")
        self.assertEqual(names[-1], "done")
        self.assertIn("summaries", names)
        self.assertIn("synthesis", names)
        self.assertLess(names.index("summaries"), names.index("synthesis"))

        papers = dict(events)["papers"]["papers"]
        ids = {p["id"] for p in papers}
        got = {}
        for e, d in events:
            if e == "summaries":
                got.update(d)
        self.assertEqual(set(got), ids)
        self.assertTrue(all(s["mode"] == "llm" for s in got.values()))
        self.assertTrue(all(s["tldr"].startswith("LLM tldr ") for s in got.values()))
        self.assertEqual(dict(events)["synthesis"]["consensus"], ["C1"])
        self.assertTrue(dict(events)["papers"]["llm"])
        self.assertTrue(all(ct.startswith("application/json") for ct in MockLLM.content_type_seen))

    def test_bad_summary_json_degrades_to_instant_summaries(self):
        MockLLM.mode = "bad_summaries"
        events = list(pipeline.run(QUERY, 10))
        names = [e for e, _ in events]
        self.assertIn("warning", names)
        self.assertNotIn("summaries", names)
        self.assertIn("synthesis", names)  # deterministic fallback still finishes the brief
        self.assertEqual(dict(events)["synthesis"]["mode"], "extractive")
        papers = dict(events)["papers"]["papers"]
        self.assertTrue(all(p["summary"]["mode"] == "heuristic" for p in papers))
        self.assertTrue(all(p["summary"]["tldr"] for p in papers))
        self.assertEqual(names[-1], "done")

    def test_bad_synthesis_json_keeps_ai_summaries(self):
        MockLLM.mode = "bad_synthesis"
        events = list(pipeline.run(QUERY, 10))
        names = [e for e, _ in events]
        self.assertIn("summaries", names)
        self.assertIn("warning", names)
        self.assertIn("synthesis", names)
        self.assertEqual(dict(events)["synthesis"]["mode"], "extractive")
        self.assertEqual(names[-1], "done")

    def test_synthesis_number_missing_from_abstracts_is_flagged(self):
        MockLLM.mode = "numbers"
        events = list(pipeline.run(QUERY, 10))
        names = [e for e, _ in events]
        self.assertIn("synthesis", names)
        self.assertIn("warning", names)
        synth = dict(events)["synthesis"]
        self.assertEqual(synth["unverified_numbers"], ["99.9%"])
        self.assertTrue(any("99.9%" in d["msg"] for e, d in events if e == "warning"))


class ServerE2ETest(Base):
    @classmethod
    def setUpClass(cls):
        import server  # noqa: E402 - imported here so env is clean

        cls.server = server
        cls.srv = server.make_server("127.0.0.1", 0)
        threading.Thread(target=cls.srv.serve_forever, daemon=True).start()
        cls.base = f"http://127.0.0.1:{cls.srv.server_port}"

    @classmethod
    def tearDownClass(cls):
        cls.srv.shutdown()
        cls.srv.server_close()

    def get(self, path):
        return urllib.request.urlopen(self.base + path, timeout=15)

    def json(self, path):
        with self.get(path) as r:
            return json.load(r)

    def test_sse_endpoint_streams_papers_and_done(self):
        with self.get("/api/search?q=retrieval+augmented+generation&n=10") as r:
            self.assertTrue(r.headers["Content-Type"].startswith("text/event-stream"))
            events = parse_sse(r.read())
        names = [e for e, _ in events]
        self.assertEqual(names[0], "papers")
        self.assertEqual(names[-1], "done")
        payload = dict(events)["papers"]
        self.assertEqual(payload["source"], "demo")
        self.assertEqual(len(payload["papers"]), 10)
        self.assertTrue(payload["clusters"])
        self.assertFalse(payload["llm"])
        synthesis = dict(events)["synthesis"]
        self.assertEqual(synthesis["mode"], "extractive")
        self.assertTrue(synthesis["overview"])
        self.assertTrue(synthesis["reading_order"])
        self.assertIn("took_ms", dict(events)["done"])

    def test_validation_returns_400(self):
        with self.assertRaises(urllib.error.HTTPError) as ctx:
            self.get("/api/search?q=x")
        self.assertEqual(ctx.exception.code, 400)
        self.assertIn("error", json.loads(ctx.exception.read()))

    def test_unknown_path_returns_404(self):
        with self.assertRaises(urllib.error.HTTPError) as ctx:
            self.get("/nope")
        self.assertEqual(ctx.exception.code, 404)

    def test_arxiv_failure_becomes_an_sse_error_event(self):
        boom = arxiv.ArxivError("arXiv is unreachable (test)")
        with mock.patch.object(pipeline, "run", side_effect=boom):
            with self.get("/api/search?q=diffusion+models&n=10") as r:
                events = parse_sse(r.read())
        self.assertEqual(len(events), 1)
        self.assertEqual(events[0][0], "error")
        self.assertIn("arXiv is unreachable", events[0][1]["msg"])

    def test_status_reports_version_and_cache(self):
        st = self.json("/api/status")
        self.assertTrue(st["ok"])
        self.assertIn("version", st)
        self.assertEqual(set(st["cache"]), {"rows", "bytes"})
        self.assertFalse(st["llm"])

    def test_cache_endpoints_report_stats_and_clear(self):
        cache.put("x", {"y": 1}, 3600)
        self.assertGreaterEqual(self.json("/api/cache")["rows"], 1)
        req = urllib.request.Request(self.base + "/api/cache/clear", method="POST")
        with urllib.request.urlopen(req, timeout=15) as r:
            self.assertGreaterEqual(json.load(r)["cleared"], 1)
        self.assertEqual(self.json("/api/cache")["rows"], 0)

    def test_cache_clear_refuses_cross_origin_posts(self):
        req = urllib.request.Request(self.base + "/api/cache/clear", method="POST",
                                     headers={"Origin": "https://evil.example"})
        with self.assertRaises(urllib.error.HTTPError) as ctx:
            urllib.request.urlopen(req, timeout=15)
        self.assertEqual(ctx.exception.code, 403)
        same = urllib.request.Request(self.base + "/api/cache/clear", method="POST",
                                      headers={"Origin": self.base})
        with urllib.request.urlopen(same, timeout=15) as r:
            self.assertEqual(r.status, 200)

    def test_pages_cannot_be_framed(self):
        with self.get("/") as r:
            self.assertEqual(r.headers["X-Frame-Options"], "DENY")
            self.assertEqual(r.headers["Referrer-Policy"], "no-referrer")
            self.assertEqual(r.headers["X-Content-Type-Options"], "nosniff")
            csp = r.headers["Content-Security-Policy"]
            self.assertIn("default-src 'none'", csp)
            self.assertIn("connect-src 'self'", csp)
            self.assertIn("frame-ancestors 'none'", csp)

    def test_json_responses_are_not_cached(self):
        with self.get("/api/cache") as r:
            self.assertEqual(r.headers["Cache-Control"], "no-store")

    def test_an_unknown_host_is_refused(self):
        req = urllib.request.Request(self.base + "/healthz", headers={"Host": "evil.example"})
        with self.assertRaises(urllib.error.HTTPError) as ctx:
            urllib.request.urlopen(req, timeout=15)
        self.assertEqual(ctx.exception.code, 403)
        local = urllib.request.Request(self.base + "/healthz",
                                       headers={"Host": f"localhost:{self.srv.server_port}"})
        with urllib.request.urlopen(local, timeout=15) as r:
            self.assertEqual(r.status, 200)

    def test_since_is_validated_and_passed_through(self):
        got = {}

        def fake(q, n, cats, offline=False, since_months=0):
            got["since_months"] = since_months
            yield "papers", {"query": q, "papers": [], "clusters": [], "source": "demo", "took_ms": 1}
            yield "done", {"took_ms": 1}

        with mock.patch.object(pipeline, "run", side_effect=fake):
            with self.get("/api/search?q=diffusion+models&n=10&since=12") as r:
                parse_sse(r.read())
        self.assertEqual(got["since_months"], 12)
        with self.assertRaises(urllib.error.HTTPError) as ctx:
            self.get("/api/search?q=diffusion+models&since=abc")
        self.assertEqual(ctx.exception.code, 400)

    def test_stream_is_kept_alive_while_the_pipeline_is_slow(self):
        def slow(q, n, cats, offline=False, since_months=0):
            yield "papers", {"query": q, "papers": [], "clusters": [], "source": "demo", "took_ms": 0}
            time.sleep(0.4)
            yield "done", {"took_ms": 400}

        os.environ["RC_SSE_PING"] = "0.05"
        self.addCleanup(os.environ.pop, "RC_SSE_PING", None)
        with mock.patch.object(pipeline, "run", side_effect=slow):
            with self.get("/api/search?q=diffusion+models&n=10") as r:
                raw = r.read()
        self.assertIn(b": ping", raw)
        self.assertEqual([e for e, _ in parse_sse(raw)], ["papers", "done"])

    def test_health_config_and_page(self):
        self.assertEqual(self.json("/healthz")["ok"], True)
        cfg = self.json("/api/config")
        self.assertEqual(cfg, {"llm": False, "agent": False, "embeddings": False, "offline": True})
        with self.get("/") as r:
            page = r.read().decode("utf-8")
        self.assertIn("<!doctype html>", page.lower())
        self.assertIn("Arxie", page)
        for marker in ('id="compare"', 'id="benchmarks"', "function renderCompare",
                       "function renderBench", 'id="stNew"', "function remember"):
            self.assertIn(marker, page)
        self.assertNotIn("innerHTML", page)


class SinceQueryTest(Base):
    """since_months becomes a day-granular arXiv submittedDate window and reaches the tool."""

    def test_since_adds_a_day_granular_window(self):
        expr = arxiv.build_query("graph neural networks", "", "and", 12)
        m = re.search(r"submittedDate:\[(\d{12}) TO (\d{12})\]", expr)
        self.assertIsNotNone(m)
        self.assertTrue(m.group(1).endswith("0000"))
        self.assertTrue(m.group(2).endswith("2359"))
        self.assertLess(m.group(1), m.group(2))

    def test_no_since_means_no_date_clause(self):
        self.assertNotIn("submittedDate", arxiv.build_query("graph neural networks"))

    def test_since_is_clamped_and_offline_ignores_it(self):
        self.assertIn("submittedDate", arxiv.build_query("x", "", "or", 999))
        papers, source = arxiv.search(QUERY, 5, "", True, 12)
        self.assertEqual(source, "demo")
        self.assertTrue(papers)

    def test_the_search_tool_passes_since(self):
        st = agent_mod.State("topic", 10, "", 12)
        with mock.patch.object(arxiv, "search", return_value=([], "arxiv")) as s:
            agent_mod._tool(st, "search_arxiv", {"query": "graph rag"})
        self.assertEqual(s.call_args[0][4], 12)
        st = agent_mod.State("topic", 10, "")
        with mock.patch.object(arxiv, "search", return_value=([], "arxiv")) as s:
            agent_mod._tool(st, "search_arxiv", {"query": "graph rag", "since_months": 6})
        self.assertEqual(s.call_args[0][4], 6)

    def test_a_search_reports_progress(self):
        st = agent_mod.State("topic", 10, "")
        with mock.patch.object(arxiv, "search", return_value=([], "arxiv")):
            _, events = agent_mod._tool(st, "search_arxiv", {"query": "graph rag"})
        self.assertEqual(events[0][0], "progress")
        self.assertIn("1/5", events[0][1]["msg"])


class CacheTest(Base):
    def setUp(self):
        super().setUp()
        os.environ.pop("RC_OFFLINE", None)  # exercise the live code path with a stubbed transport
        self.calls = {"n": 0}
        original = arxiv._http
        self.addCleanup(setattr, arxiv, "_http", original)

        def fake_http(url):
            self.calls["n"] += 1
            return fixture_text()

        arxiv._http = fake_http

    def test_second_search_is_served_from_cache(self):
        p1, s1 = arxiv.search(QUERY, 10)
        p2, s2 = arxiv.search(QUERY, 10)
        self.assertEqual(s1, "arxiv")
        self.assertEqual(s2, "cache")
        self.assertEqual(self.calls["n"], 1)
        self.assertEqual([p["id"] for p in p1], [p["id"] for p in p2])
        self.assertEqual(len(p1), 13)

    def test_and_query_broadens_to_or_when_results_are_too_few(self):
        papers, source = arxiv.search(QUERY, 50)  # fixture has only 13 < 50
        self.assertEqual(source, "arxiv")
        self.assertEqual(self.calls["n"], 2)  # AND fetch, then OR fallback
        self.assertEqual(len(papers), 13)


class CacheResilienceTest(Base):
    """A broken cache path must degrade to "no cache", never crash a search."""

    def test_unwritable_cache_is_a_miss_and_put_is_ignored(self):
        os.makedirs(os.environ["RC_CACHE"])  # a directory where sqlite wants its file
        self.assertIsNone(cache.get("missing"))
        cache.put("k", {"a": 1})  # must not raise


class CachePruneTest(Base):
    """Puts drop expired rows and old overflow, so the cache file stays small."""

    def count(self) -> int:
        c = cache._conn()
        try:
            return c.execute("SELECT COUNT(*) FROM kv").fetchone()[0]
        finally:
            c.close()

    def test_expired_rows_are_dropped_on_put(self):
        cache.put("old", {"a": 1})
        c = cache._conn()
        try:
            with c:
                c.execute("UPDATE kv SET ts = ?", (time.time() - cache.MAX_AGE - 60,))
        finally:
            c.close()
        cache.put("new", {"b": 2})
        self.assertIsNone(cache.get("old"))
        self.assertEqual(cache.get("new"), {"b": 2})
        self.assertEqual(self.count(), 1)

    def test_row_cap_keeps_the_newest(self):
        with mock.patch.object(cache, "MAX_ROWS", 3):
            for i in range(5):
                cache.put(f"k{i}", i)
            self.assertEqual(self.count(), 3)
            self.assertIsNone(cache.get("k0"))
            self.assertEqual(cache.get("k4"), 4)


class CacheExpiryTest(Base):
    """Expiry is stored per entry (not only inferred from a caller's ttl), and stats/clear work."""

    def test_expired_entry_is_a_miss_without_a_ttl_argument(self):
        cache.put("short", {"a": 1}, 0.05)
        time.sleep(0.15)
        self.assertIsNone(cache.get("short"))
        cache.put("keep", {"b": 2}, 3600)
        self.assertEqual(cache.get("keep"), {"b": 2})
        self.assertEqual(cache.get("keep", 0), {"b": 2})  # a stored expiry beats a tiny ttl

    def test_stats_and_clear(self):
        cache.put("a", 1, 3600)
        self.assertEqual(cache.stats()["rows"], 1)
        self.assertGreater(cache.stats()["bytes"], 0)
        self.assertEqual(cache.clear(), 1)
        self.assertEqual(cache.stats()["rows"], 0)

    def test_an_old_cache_file_is_upgraded_in_place(self):
        import sqlite3

        c = sqlite3.connect(os.environ["RC_CACHE"])
        c.execute("CREATE TABLE kv (k TEXT PRIMARY KEY, v TEXT NOT NULL, ts REAL NOT NULL)")
        c.execute("INSERT INTO kv VALUES ('old', ? , ?)", (json.dumps("v"), time.time() - 30))
        c.commit()
        c.close()
        self.assertEqual(cache.get("old"), "v")
        cache.put("new", "n", 3600)
        self.assertEqual(cache.get("new"), "n")
        self.assertEqual(cache.get("old"), "v")

    def test_an_expired_entry_is_a_miss(self):
        cache.put("done", 1, 0.01)
        time.sleep(0.05)
        self.assertIsNone(cache.get("done"))


class SseWriteTest(Base):
    """A client that hangs up mid-stream ends the search, it never raises (Windows 10053)."""

    def test_dropped_client_is_reported_not_raised(self):
        import server  # noqa: E402 - imported here, like ServerE2ETest

        wfile = mock.Mock()
        wfile.write.side_effect = ConnectionAbortedError(10053, "connection aborted")
        self.assertFalse(server._write_sse(wfile, "step", {"n": 1}))

    def test_frame_is_written_and_flushed(self):
        import server  # noqa: E402

        wfile = mock.Mock()
        self.assertTrue(server._write_sse(wfile, "step", {"n": 1}))
        self.assertEqual(wfile.write.call_args[0][0], b'event: step\ndata: {"n": 1}\n\n')
        wfile.flush.assert_called_once()

    def test_comment_keepalive_is_a_valid_frame(self):
        import server  # noqa: E402

        wfile = mock.Mock()
        self.assertTrue(server._write_comment(wfile))
        self.assertEqual(wfile.write.call_args[0][0], b": ping\n\n")
        wfile = mock.Mock()
        wfile.write.side_effect = ConnectionAbortedError(10053, "connection aborted")
        self.assertFalse(server._write_comment(wfile))


class FlakyHandler(BaseHTTPRequestHandler):
    codes: list[int] = []
    calls = 0

    def log_message(self, *a):
        pass

    def do_GET(self):
        FlakyHandler.calls += 1
        code = FlakyHandler.codes.pop(0) if FlakyHandler.codes else 200
        body = b"<feed/>" if code == 200 else b"nope"
        self.send_response(code)
        self.send_header("Content-Length", str(len(body)))
        self.end_headers()
        self.wfile.write(body)


class ToolCallParserTest(Base):
    """Local models often emit the call as JSON in `content`; the agent must recover it."""

    def names(self, text):
        return [c["function"]["name"] for c in agent_mod._tool_calls_from_content(text)]

    def test_bare_object_with_arguments(self):
        calls = agent_mod._tool_calls_from_content(
            '{"name": "search_arxiv", "arguments": {"query": "graph rag"}}'
        )
        self.assertEqual(calls[0]["function"]["name"], "search_arxiv")
        self.assertEqual(json.loads(calls[0]["function"]["arguments"]), {"query": "graph rag"})

    def test_tool_and_parameters_synonyms(self):
        calls = agent_mod._tool_calls_from_content('{"tool": "rank_and_map", "parameters": {"top_n": 10}}')
        self.assertEqual(json.loads(calls[0]["function"]["arguments"]), {"top_n": 10})

    def test_openai_wrapper_and_fenced_json(self):
        text = '```json\n{"tool_calls": [{"function": {"name": "rank_and_map", "arguments": "{}"}}]}\n```'
        self.assertEqual(self.names(text), ["rank_and_map"])

    def test_list_and_string_arguments(self):
        text = '[{"name":"search_arxiv","arguments":"{\\"query\\": \\"x\\"}"},' \
               '{"name":"read_abstracts","arguments":{"ids":[]}}]'
        self.assertEqual(self.names(text), ["search_arxiv", "read_abstracts"])

    def test_prose_is_not_a_tool_call(self):
        self.assertEqual(self.names("RAG combines retrieval with generation."), [])
        self.assertEqual(self.names(""), [])
        self.assertEqual(self.names("{broken json"), [])


class VerifyTest(Base):
    def test_supported_numbers_pass(self):
        source = "It improves exact match by 8.2% and reduces retrievals by 30% with 4-bit weights."
        text = "Gains 8.2%, 30% fewer retrievals, 4-bit quantisation, top-5 accuracy."
        self.assertEqual(verify.unsupported(text, source), [])

    def test_invented_numbers_are_flagged_once(self):
        source = "It improves exact match by 8.2% and reduces retrievals by 30%."
        text = "Gains 9.4% and 12%, with 9.4% again; top-5 is fine."
        self.assertEqual(verify.unsupported(text, source), ["9.4%", "12%"])

    def test_small_numbers_and_sentence_numbering_are_ignored(self):
        self.assertEqual(verify.unsupported("1. First, 2. Second, GPT-4 and top-5.", ""), [])

    def test_summaries_flag_numbers_missing_from_the_abstract(self):
        batch = [{"id": "2401.00001", "title": "T", "abstract": "It improves accuracy by 8.2%."}]
        fake = {"papers": [{"id": "2401.00001", "tldr": "Accuracy rises 9.4%.", "method": "m"}]}
        with mock.patch.object(llm, "chat_json", return_value=fake):
            got = llm.summarize_batch(batch)
        self.assertEqual(got["2401.00001"]["unverified"], ["9.4%"])


class HttpRetryTest(Base):
    @classmethod
    def setUpClass(cls):
        cls.srv = ThreadingHTTPServer(("127.0.0.1", 0), FlakyHandler)
        threading.Thread(target=cls.srv.serve_forever, daemon=True).start()
        cls.url = f"http://127.0.0.1:{cls.srv.server_port}/api/query"

    @classmethod
    def tearDownClass(cls):
        cls.srv.shutdown()
        cls.srv.server_close()

    def setUp(self):
        super().setUp()
        self._gap, self._last = arxiv.MIN_GAP, arxiv._last_call
        arxiv.MIN_GAP = 0  # no need to wait 3 s between retries in a test
        arxiv._last_call = 0
        self.addCleanup(self._restore_http)
        FlakyHandler.codes = []
        FlakyHandler.calls = 0

    def _restore_http(self):
        arxiv.MIN_GAP, arxiv._last_call = self._gap, self._last

    def test_503_is_retried_once_then_succeeds(self):
        FlakyHandler.codes = [503]
        self.assertEqual(arxiv._http(self.url), "<feed/>")
        self.assertEqual(FlakyHandler.calls, 2)

    def test_429_twice_raises_clear_error(self):
        FlakyHandler.codes = [429, 429]
        with self.assertRaises(arxiv.ArxivError) as ctx:
            arxiv._http(self.url)
        self.assertEqual(FlakyHandler.calls, 2)
        self.assertIn("429", str(ctx.exception))
        self.assertIn("RC_OFFLINE=1", str(ctx.exception))

    def test_non_retryable_status_fails_immediately(self):
        FlakyHandler.codes = [400, 200]
        with self.assertRaises(arxiv.ArxivError) as ctx:
            arxiv._http(self.url)
        self.assertEqual(FlakyHandler.calls, 1)
        self.assertIn("400", str(ctx.exception))


if __name__ == "__main__":
    unittest.main()
