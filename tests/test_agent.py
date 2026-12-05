"""Agent loop tests against a scripted mock OpenAI-compatible server. No network, no real model."""
import json
import os
import sys
import tempfile
import threading
import unittest
from http.server import BaseHTTPRequestHandler, HTTPServer
from unittest import mock

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)


def call(name, **args):
    return {"role": "assistant", "content": "", "tool_calls": [
        {"id": f"c_{name}", "type": "function", "function": {"name": name, "arguments": json.dumps(args)}}]}


class Mock(BaseHTTPRequestHandler):
    script: list = []
    seen: list = []

    def log_message(self, *a):
        pass

    def do_POST(self):
        body = json.loads(self.rfile.read(int(self.headers["Content-Length"])))
        if "tools" in body:  # agent turn
            Mock.seen.append(body["messages"])
            msg = Mock.script.pop(0) if Mock.script else {"role": "assistant", "content": "done"}
        elif body["messages"][0]["content"].startswith("TASK=synthesis"):  # llm.synthesize (quick-pipeline fallback)
            msg = {"role": "assistant", "content": json.dumps({"consensus": ["c"], "tensions": [], "gaps": []})}
        else:  # llm.summarize_batch
            papers = json.loads(body["messages"][1]["content"])["papers"]
            msg = {"role": "assistant", "content": json.dumps({"papers": [
                {"id": p["id"], "tldr": "LLM tldr " + p["id"], "method": "m"} for p in papers]})}
        out = json.dumps({"choices": [{"message": msg}]}).encode()
        self.send_response(200)
        self.send_header("Content-Length", str(len(out)))
        self.end_headers()
        self.wfile.write(out)


class AgentTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.srv = HTTPServer(("127.0.0.1", 0), Mock)
        threading.Thread(target=cls.srv.serve_forever, daemon=True).start()
        os.environ.update(RC_OFFLINE="1", RC_LLM_MODEL="mock", RC_CACHE=tempfile.mkdtemp() + "/c.sqlite",
                          RC_LLM_URL=f"http://127.0.0.1:{cls.srv.server_port}")
        from rc import agent
        cls.agent = agent

    @classmethod
    def tearDownClass(cls):
        cls.srv.shutdown()
        cls.srv.server_close()

    def run_agent(self, script):
        Mock.script, Mock.seen = list(script), []
        return list(self.agent.run("retrieval-augmented generation", 10))

    def test_full_loop(self):
        ev = self.run_agent([
            call("search_arxiv", query="retrieval augmented generation", max_results=20),
            call("search_arxiv", query="knowledge graph question answering"),
            call("rank_and_map", top_n=10),
            call("summarize_papers", ids=["9999.00001", "9999.00004", "9999.00007"]),
            call("submit_report", overview="Overview.", consensus=["a [9999.00004]"], tensions=["b"], gaps=["c"],
                 reading_order=["9999.00001", "nope", "9999.00004"]),
        ])
        names = [e for e, _ in ev]
        self.assertEqual(names[-1], "done")
        for needed in ("papers", "summaries", "synthesis"):
            self.assertIn(needed, names)
        steps = [d for e, d in ev if e == "step" and d["status"] == "ok"]
        self.assertEqual([s["tool"] for s in steps],
                         ["search_arxiv", "search_arxiv", "rank_and_map", "summarize_papers", "submit_report"])
        self.assertEqual(steps[1]["note"].split()[0], "+0")  # offline fixture: 2nd search adds nothing new
        report = dict(ev)["synthesis"]
        self.assertEqual(report["reading_order"], ["9999.00001", "9999.00004"])  # invented id dropped
        papers = dict(ev)["papers"]
        self.assertEqual(len(papers["papers"]), 10)
        self.assertTrue(papers["agent"])
        # the model saw each tool result before its next turn
        self.assertEqual(Mock.seen[-1][-1]["role"], "tool")

    def test_bad_tool_calls_are_fed_back_not_fatal(self):
        ev = self.run_agent([
            call("does_not_exist"),
            call("summarize_papers", ids=["9999.00001"]),          # before rank_and_map
            call("search_arxiv", query="retrieval augmented generation"),
            call("rank_and_map"),
            call("submit_report", overview="ok", reading_order=[]),
        ])
        statuses = [(d["tool"], d["status"]) for e, d in ev if e == "step" and d["status"] != "running"]
        self.assertEqual(statuses[0], ("does_not_exist", "error"))
        self.assertEqual(statuses[1], ("summarize_papers", "error"))
        self.assertIn(("submit_report", "ok"), statuses)
        tool_msgs = [m for m in Mock.seen[1] if m["role"] == "tool"]
        self.assertIn("unknown tool", tool_msgs[0]["content"])

    def test_tool_call_in_content_is_recovered(self):
        script = [
            {"role": "assistant", "content": json.dumps({"name": "search_arxiv", "arguments": {"query": "rag"}})},
            call("rank_and_map"),
            call("submit_report", overview="ok", reading_order=[]),
        ]
        ev = self.run_agent(script)
        statuses = [(d["tool"], d["status"]) for e, d in ev if e == "step" and d["status"] != "running"]
        self.assertEqual(statuses[0], ("search_arxiv", "ok"))
        self.assertIn(("submit_report", "ok"), statuses)

    def test_report_with_invented_number_is_flagged(self):
        ev = self.run_agent([
            call("search_arxiv", query="retrieval augmented generation"),
            call("rank_and_map"),
            call("submit_report", overview="It improves accuracy by 99.9%.", reading_order=[]),
        ])
        report = dict(ev)["synthesis"]
        self.assertEqual(report["unverified_numbers"], ["99.9%"])
        warnings = [d["msg"] for e, d in ev if e == "warning"]
        self.assertTrue(any("99.9%" in w for w in warnings))

    def test_verbose_trace_written_and_truncated(self):
        trace = os.path.join(tempfile.mkdtemp(), "agent-trace.jsonl")
        os.environ["RC_VERBOSE"] = "1"
        os.environ["RC_TRACE"] = trace
        try:
            ev = self.run_agent([
                call("search_arxiv", query="retrieval augmented generation"),
                call("rank_and_map"),
                call("submit_report", overview="ok", reading_order=[]),
            ])
        finally:
            del os.environ["RC_VERBOSE"]
            del os.environ["RC_TRACE"]
        self.assertEqual(ev[-1][0], "done")
        with open(trace, encoding="utf-8") as f:
            lines = [json.loads(line) for line in f]
        self.assertTrue({"request", "response", "tool"}.issubset({line["kind"] for line in lines}))
        self.assertTrue(all(len(json.dumps(line)) < 12000 for line in lines))

    def test_model_that_never_uses_tools_still_gives_results(self):
        ev = self.run_agent([{"role": "assistant", "content": "I think RAG is great."}] * 5)
        names = [e for e, _ in ev]
        self.assertIn("warning", names)
        self.assertIn("papers", names)   # deterministic fallback to the quick pipeline
        self.assertIn("synthesis", names)
        self.assertEqual(names[-1], "done")

    def test_step_limit_falls_back_to_gathered_papers(self):
        os.environ["RC_AGENT_STEPS"] = "3"
        try:
            ev = self.run_agent([call("search_arxiv", query="rag")] * 5)
        finally:
            del os.environ["RC_AGENT_STEPS"]
        names = [e for e, _ in ev]
        self.assertIn("warning", names)
        self.assertIn("papers", names)

    def test_deeper_tools_loop(self):
        related = [{"id": "2401.00009", "title": "Citing", "year": 2024, "url": "u", "citations": 3}]
        with mock.patch.object(self.agent.scholar, "graph", return_value=related):
            ev = self.run_agent([
                call("search_arxiv", query="retrieval augmented generation"),
                call("rank_and_map", top_n=10),
                call("summarize_papers", ids=["9999.00001", "9999.00004"]),
                call("compare_papers", ids=["9999.00001", "9999.00004"]),
                call("find_benchmarks", ids=["9999.00001", "9999.00004"]),
                call("get_citations", id="9999.00001"),
                call("read_full_text", ids=["9999.00001"]),
                call("submit_report", overview="ok", reading_order=[]),
            ])
        statuses = {d["tool"]: d["status"] for e, d in ev if e == "step" and d["status"] != "running"}
        self.assertEqual(statuses["compare_papers"], "ok")
        self.assertEqual(statuses["find_benchmarks"], "ok")
        self.assertEqual(statuses["get_citations"], "ok")
        self.assertEqual(statuses["read_full_text"], "error")  # offline: full text needs live arXiv
        self.assertEqual(ev[-1][0], "done")


if __name__ == "__main__":
    unittest.main()
