"""Offline tests for Phase 6: full-page reading, the citation graph, the CLI and the MCP server.

No network: the fulltext and scholar transports are stubbed, quick mode uses the demo fixture.
Run with: python -m unittest discover -s tests -v
"""
import io
import json
import os
import sys
import tempfile
import unittest
from contextlib import redirect_stderr, redirect_stdout
from unittest import mock

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)

import rc.__main__ as cli  # noqa: E402
import rc.mcp as mcp  # noqa: E402
from rc import agent, arxiv, fulltext, pipeline, rank, scholar  # noqa: E402

ENV_KEYS = (
    "RC_OFFLINE", "RC_CACHE", "RC_S2_URL", "RC_S2_KEY", "RC_S2_ENRICH",
    "RC_LLM_URL", "RC_LLM_MODEL", "RC_LLM_KEY", "RC_EMBED_URL", "RC_EMBED_MODEL",
    "RC_ENV_FILE", "RC_ARXIV_URL",
)

HTML = """<!doctype html><html><body>
<nav>Skip me</nav>
<h1>A title</h1>
<section><h2>1 Introduction</h2><p>This is the introduction paragraph and it is long enough to keep.</p></section>
<section><h2>2 Related Work</h2><p>Prior methods are limited in several ways.</p></section>
<section><h2>3 Method</h2><p>We propose a new framework for the problem.</p></section>
<section><h2>4 Results</h2><p>It improves exact match by 8.2% on Natural Questions.</p></section>
<script>var x = 1;</script>
</body></html>"""

S2 = {"data": [
    {"citingPaper": {
        "paperId": "abc", "title": "A citing paper", "year": 2024, "venue": "NeurIPS",
        "authors": [{"name": "A. One"}], "externalIds": {"ArXiv": "2401.00009"}, "citationCount": 7}},
    {"citingPaper": {
        "paperId": "def", "title": "Another paper", "year": 2023, "venue": "",
        "authors": [{"name": "B. Two"}], "externalIds": {}, "citationCount": 2}},
]}


class Base(unittest.TestCase):
    def setUp(self):
        self._saved = {k: os.environ.get(k) for k in ENV_KEYS}
        for k in ENV_KEYS:
            os.environ.pop(k, None)
        self.tmp = tempfile.mkdtemp(prefix="rc_extras_")
        os.environ["RC_CACHE"] = os.path.join(self.tmp, "cache.sqlite")
        os.environ["RC_OFFLINE"] = "1"
        os.environ["RC_ENV_FILE"] = os.path.join(self.tmp, "no-such.env")
        self.addCleanup(self._restore)

    def _restore(self):
        for k, v in self._saved.items():
            if v is None:
                os.environ.pop(k, None)
            else:
                os.environ[k] = v


class FullTextTest(Base):
    def test_extract_keeps_introduction_and_results_only(self):
        doc = fulltext.extract(HTML, "2401.12345")
        self.assertIn("introduction paragraph", doc["intro"])
        self.assertIn("8.2%", doc["results"])
        self.assertNotIn("Skip me", doc["intro"])
        self.assertNotIn("var x", doc["results"])
        self.assertIn("introduction", doc["sections"])
        self.assertEqual(doc["source"], "arxiv-html")

    def test_html_without_headings_uses_first_paragraphs(self):
        doc = fulltext.extract("<p>" + "A plain paragraph without headings. " * 4 + "</p>")
        self.assertTrue(doc["intro"])
        self.assertEqual(doc["results"], "")

    def test_get_fetches_once_then_reads_cache(self):
        os.environ.pop("RC_OFFLINE", None)
        calls = {"n": 0}

        def fake(url):
            calls["n"] += 1
            return HTML

        with mock.patch.object(fulltext, "_fetch", side_effect=fake):
            first = fulltext.get("2401.12345")
            second = fulltext.get("2401.12345")
        self.assertEqual(calls["n"], 1)
        self.assertEqual(first, second)
        self.assertIn("introduction paragraph", first["intro"])

    def test_offline_and_invalid_ids_are_clear_errors(self):
        os.environ["RC_OFFLINE"] = "1"
        with self.assertRaises(fulltext.FullTextError):
            fulltext.get("2401.12345")
        with self.assertRaises(fulltext.FullTextError):
            fulltext.get("<script>")

    def test_transport_failure_is_a_fulltext_error(self):
        os.environ.pop("RC_OFFLINE", None)
        with mock.patch.object(fulltext, "_fetch", side_effect=arxiv.ArxivError("no network")):
            with self.assertRaises(fulltext.FullTextError):
                fulltext.get("2401.12345")


class ScholarTest(Base):
    def test_citations_are_mapped_and_most_cited_first(self):
        with mock.patch.object(scholar, "_get_json", return_value=S2):
            rows = scholar.graph("2401.12345", "citations", 10)
        self.assertEqual([r["id"] for r in rows], ["2401.00009", ""])
        self.assertEqual(rows[0]["citations"], 7)
        self.assertTrue(rows[0]["url"].startswith("https://arxiv.org/abs/"))
        self.assertIn("semanticscholar.org", rows[1]["url"])

    def test_second_lookup_is_cached(self):
        with mock.patch.object(scholar, "_get_json", return_value=S2) as get:
            scholar.graph("2401.12345", "references", 10)
            scholar.graph("2401.12345", "references", 10)
        self.assertEqual(get.call_count, 1)

    def test_bad_ids_and_kinds_are_clear_errors(self):
        with self.assertRaises(scholar.ScholarError):
            scholar.graph("not an id", "citations", 10)
        with self.assertRaises(scholar.ScholarError):
            scholar.graph("2401.12345", "coauthors", 10)
        with mock.patch.object(scholar, "_get_json", side_effect=scholar.ScholarError("down")):
            with self.assertRaises(scholar.ScholarError):
                scholar.graph("2401.12346", "citations", 10)


class McpTest(Base):
    def state(self):
        return agent.State("", 15, "")

    def test_initialize_list_and_call(self):
        st = self.state()
        init = mcp.handle(st, {"jsonrpc": "2.0", "id": 1, "method": "initialize"})
        self.assertEqual(init["result"]["serverInfo"]["name"], "arxie")
        names = [t["name"] for t in mcp.handle(st, {"id": 2, "method": "tools/list"})["result"]["tools"]]
        self.assertIn("search_arxiv", names)
        self.assertIn("read_full_text", names)
        call = mcp.handle(st, {"id": 3, "method": "tools/call",
                               "params": {"name": "search_arxiv", "arguments": {"query": "rag"}}})
        result = call["result"]
        self.assertFalse(result["isError"])
        data = json.loads(result["content"][0]["text"])
        self.assertEqual(data["added"], 13)  # the offline fixture has 13 papers

    def test_tool_error_is_a_result_not_a_crash(self):
        st = self.state()
        bad = mcp.handle(st, {"id": 4, "method": "tools/call",
                              "params": {"name": "read_full_text", "arguments": {"ids": ["2401.00001"]}}})
        self.assertTrue(bad["result"]["isError"])
        self.assertIn("rank_and_map", bad["result"]["content"][0]["text"])

    def test_unknown_method_and_notifications(self):
        st = self.state()
        self.assertEqual(mcp.handle(st, {"id": 5, "method": "nope"})["error"]["code"], -32601)
        self.assertIsNone(mcp.handle(st, {"method": "notifications/initialized"}))


class CliTest(Base):
    def test_markdown_brief_offline(self):
        buf = io.StringIO()
        with redirect_stdout(buf):
            code = cli.main(["retrieval-augmented generation", "-n", "10", "--offline"])
        out = buf.getvalue()
        self.assertEqual(code, 0)
        self.assertIn("# Research brief: retrieval-augmented generation", out)
        self.assertIn("10 papers", out)
        self.assertIn("## Papers", out)
        self.assertIn("## Themes", out)
        self.assertIn("brief extractive", out)
        self.assertIn("## Consensus", out)
        self.assertIn("## Reading order", out)
        self.assertIn("## Try next", out)

    def test_too_short_topic_is_a_usage_error(self):
        with self.assertRaises(SystemExit):
            with redirect_stdout(io.StringIO()), redirect_stderr(io.StringIO()):
                cli.main(["x"])

    def test_json_output_offline(self):
        buf = io.StringIO()
        with redirect_stdout(buf):
            code = cli.main(["retrieval-augmented generation", "-n", "5", "--offline", "--json"])
        out = json.loads(buf.getvalue())
        self.assertEqual(code, 0)
        self.assertEqual(out["source"], "demo")
        self.assertEqual(len(out["papers"]), 5)
        self.assertIn("clusters", out)
        self.assertEqual(out["warnings"], [])
        self.assertEqual(out["synthesis"]["mode"], "extractive")
        self.assertTrue(out["synthesis"]["reading_order"])
        self.assertTrue(out["synthesis"]["next_queries"])

    def test_agent_mode_without_a_model_is_a_clear_error(self):
        err = io.StringIO()
        with redirect_stdout(io.StringIO()), redirect_stderr(err):
            code = cli.main(["retrieval-augmented generation", "--mode", "agent", "--offline"])
        self.assertEqual(code, 1)
        self.assertIn("RC_LLM_URL", err.getvalue())

    def test_since_range_is_validated(self):
        with self.assertRaises(SystemExit):
            with redirect_stdout(io.StringIO()), redirect_stderr(io.StringIO()):
                cli.main(["retrieval-augmented generation", "--since", "500", "--offline"])


class PaperDict(Base):
    def paper(self, pid="2401.00001"):
        return {"id": pid, "title": "T", "abstract": "It improves accuracy by 8.2% on Natural Questions."}

    def state(self):
        st = agent.State("retrieval augmented generation", 15, "")
        pid = "2401.00001"
        st.papers = {pid: self.paper(pid)}
        st.payload = {"papers": [{"id": pid, "title": "T", "summary": {"problem": "p"}}]}
        return st, pid


class ToolBudgetTest(PaperDict):
    def test_full_text_budget(self):
        st, pid = self.state()
        doc = {"intro": "i", "results": "r", "sections": []}
        with mock.patch.object(fulltext, "get", return_value=doc):
            for _ in range(agent.MAX_FULLTEXT):
                agent._tool(st, "read_full_text", {"ids": [pid]})
            with self.assertRaises(ValueError):
                agent._tool(st, "read_full_text", {"ids": [pid]})

    def test_graph_budget(self):
        st, pid = self.state()
        with mock.patch.object(scholar, "graph", return_value=[]):
            for _ in range(agent.MAX_GRAPH):
                agent._tool(st, "get_citations", {"id": pid})
            with self.assertRaises(ValueError):
                agent._tool(st, "get_citations", {"id": pid})

    def test_compare_and_benchmarks_from_summaries(self):
        st, pid = self.state()
        pid2 = "2401.00002"
        st.papers[pid2] = self.paper(pid2)
        st.payload["papers"].append({"id": pid2, "title": "T2", "summary": {"problem": "p2"}})
        st.summaries = {
            pid: {"problem": "p", "method": "m", "results": "r",
                  "benchmarks": ["Natural Questions"], "highlights": ["8.2%"]},
            pid2: {"problem": "p2", "method": "m2", "results": "r2",
                   "benchmarks": ["Natural Questions"], "highlights": ["9.1%"]},
        }
        out, _ = agent._tool(st, "compare_papers", {"ids": [pid, pid2]})
        self.assertEqual(len(out["comparison"]), 2)
        self.assertEqual(out["comparison"][0]["method"], "m")
        with self.assertRaises(ValueError):
            agent._tool(st, "compare_papers", {"ids": [pid]})
        with self.assertRaises(ValueError):
            agent._tool(st, "compare_papers", {"ids": [pid, pid]})  # duplicates collapse to one id
        out, _ = agent._tool(st, "find_benchmarks", {"ids": [pid, pid2]})
        self.assertEqual(out["shared"], [{"dataset": "Natural Questions", "papers": [pid, pid2]}])
        self.assertEqual(len(out["by_paper"]), 2)


class ScholarEnrichTest(Base):
    """Optional citation counts: batched, cached, and never allowed to break a search."""

    def test_batch_stats_are_cached(self):
        calls = []

        def fake(url, payload):
            calls.append((url, payload))
            return [{"citationCount": 12, "influentialCitationCount": 3},
                    {"citationCount": 4, "influentialCitationCount": 0}]

        with mock.patch.object(scholar, "_post_json", fake):
            got = scholar.stats(["2401.00001", "2401.00002", "2401.00001"])
            self.assertEqual(got["2401.00001"], {"citations": 12, "influential": 3})
            self.assertEqual(got["2401.00002"]["citations"], 4)
            self.assertEqual(len(calls), 1)
            self.assertEqual(calls[0][1]["ids"], ["ARXIV:2401.00001", "ARXIV:2401.00002"])
            again = scholar.stats(["2401.00001"])
        self.assertEqual(again["2401.00001"]["citations"], 12)
        self.assertEqual(len(calls), 1)  # second call is served from the SQLite cache

    def test_invalid_ids_are_skipped(self):
        with mock.patch.object(scholar, "_post_json", return_value=[]) as post:
            scholar.stats(["not-an-id", "2401.00001"])
        self.assertEqual(post.call_args[0][1]["ids"], ["ARXIV:2401.00001"])

    def test_enrichment_failure_degrades_to_a_warning(self):
        os.environ["RC_S2_ENRICH"] = "1"
        cand = [{
            "id": "2401.00001", "title": "retrieval augmented generation",
            "abstract": "retrieval augmented generation", "authors": ["A. One"],
            "published": "2025-01-01", "categories": ["cs.CL"], "primary": "cs.CL",
            "url": "https://arxiv.org/abs/2401.00001", "pdf": "",
        }]
        with mock.patch.object(pipeline.arxiv, "search", return_value=(cand, "arxiv")), \
                mock.patch.object(scholar, "enrich", side_effect=scholar.ScholarError("down")):
            events = list(pipeline.run("retrieval-augmented generation", 5))
        names = [event for event, _ in events]
        self.assertIn("warning", names)
        self.assertIn("papers", names)
        papers = dict(events)["papers"]["papers"]
        self.assertTrue(papers)
        self.assertEqual(dict(events)["papers"]["ranker"], "hybrid")  # no influence applied

    def test_enrichment_is_skipped_for_demo_data(self):
        os.environ["RC_S2_ENRICH"] = "1"
        with mock.patch.object(scholar, "enrich") as enrich:
            events = list(pipeline.run("retrieval-augmented generation", 5))
        enrich.assert_not_called()
        self.assertEqual(dict(events)["papers"]["source"], "demo")

    def test_influence_breaks_a_tie_only(self):
        tie = [
            {"id": "a", "title": "alpha beta", "abstract": "alpha beta"},
            {"id": "b", "title": "alpha beta", "abstract": "alpha beta"},
        ]
        _, order = rank.rank("alpha beta", tie, influence={"b": 10})
        self.assertEqual(order[0], 1)
        mixed = [
            {"id": "a", "title": "retrieval augmented generation", "abstract": "retrieval augmented generation"},
            {"id": "b", "title": "unrelated topic", "abstract": "unrelated topic"},
        ]
        _, order = rank.rank("retrieval augmented generation", mixed, influence={"b": 10000})
        self.assertEqual(order[0], 0)  # relevance still leads

    def test_trending_flags_recent_top_quartile(self):
        papers = [
            {"id": f"p{i}", "citations": c, "published": "2025-01-01"}
            for i, c in enumerate([1, 2, 3, 100])
        ]
        pipeline._mark_trending(papers)
        self.assertTrue(papers[-1].get("trending"))
        self.assertFalse(papers[0].get("trending"))


class EnvLoadTest(Base):
    """The CLI and MCP server read the same .env as the web app, and real env vars win."""

    def test_parse_skips_comments_and_strips_quotes(self):
        from rc import envload

        got = envload.parse('# note\nA=1\nB = "two" \nnot a pair\n')
        self.assertEqual(got, {"A": "1", "B": "two"})

    def test_load_fills_missing_values_only(self):
        from rc import envload

        path = os.path.join(self.tmp, "x.env")
        with open(path, "w", encoding="utf-8") as f:
            f.write("RC_TEST_NEW=from-file\nRC_TEST_KEEP=from-file\n")
        os.environ["RC_TEST_KEEP"] = "from-env"
        self.addCleanup(os.environ.pop, "RC_TEST_NEW", None)
        self.addCleanup(os.environ.pop, "RC_TEST_KEEP", None)
        self.assertEqual(envload.load(path), 1)
        self.assertEqual(os.environ["RC_TEST_NEW"], "from-file")
        self.assertEqual(os.environ["RC_TEST_KEEP"], "from-env")

    def test_a_missing_file_is_not_an_error(self):
        from rc import envload

        self.assertEqual(envload.load(os.path.join(self.tmp, "absent.env")), 0)

    def test_cli_loads_the_env_file_before_choosing_a_mode(self):
        from rc import envload

        with mock.patch.object(envload, "load") as load, redirect_stdout(io.StringIO()):
            cli.main(["retrieval-augmented generation", "--offline"])
        self.assertTrue(load.called)

    def test_the_arxiv_endpoint_is_read_after_import(self):
        os.environ["RC_ARXIV_URL"] = "https://example.invalid/api"
        self.assertEqual(arxiv._api(), "https://example.invalid/api")
        os.environ.pop("RC_ARXIV_URL", None)
        self.assertEqual(arxiv._api(), arxiv.DEFAULT_API)


if __name__ == "__main__":
    unittest.main()
