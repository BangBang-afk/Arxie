"""The extractive brief must be useful, honest and completely model-free."""
import os
import sys
import unittest

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)

from rc import brief  # noqa: E402


def paper(pid, cluster, title, score, benchmarks=(), highlights=(), results="improves by 5%", weak=False):
    return {
        "id": pid,
        "title": title,
        "cluster": cluster,
        "score": score,
        "published": "2025-01-01",
        "weak": weak,
        "summary": {
            "tldr": title,
            "results": results,
            "benchmarks": list(benchmarks),
            "highlights": list(highlights),
        },
    }


CLUSTERS = [
    {"id": 0, "label": "dense retrieval", "size": 2},
    {"id": 1, "label": "graph retrieval", "size": 1},
    {"id": 2, "label": "evaluation", "size": 1},
]


class BriefTest(unittest.TestCase):
    def setUp(self):
        self.papers = [
            paper("a", 0, "A dense retriever", 0.9, ["HotpotQA"], ["11.7%"]),
            paper("b", 0, "A compact retriever", 0.8, ["HotpotQA"], ["7.5%"]),
            paper("c", 1, "Graph retrieval", 0.7, ["MuSiQue"], ["4.0%"]),
            paper("d", 2, "A faithfulness benchmark", 0.6, [], []),
        ]

    def test_brief_has_all_sections_and_reading_order(self):
        out = brief.build("retrieval augmented generation", self.papers, CLUSTERS)
        self.assertEqual(out["mode"], "extractive")
        self.assertIn("4 papers", out["overview"])
        self.assertIn("dense retrieval", out["overview"])
        self.assertTrue(any("HotpotQA" in x for x in out["consensus"]))
        self.assertTrue(any("splits" in x for x in out["tensions"]))
        self.assertTrue(any("Single-paper themes" in x for x in out["gaps"]))
        self.assertTrue(any("1 of 4 papers" in x for x in out["gaps"]))
        self.assertEqual(out["reading_order"][0], "a")  # closest match reads first
        self.assertEqual(set(out["reading_order"]), {"a", "b", "c", "d"})
        self.assertEqual(len(out["reading_order"]), len(set(out["reading_order"])))

    def test_different_numbers_on_one_benchmark_are_flagged_as_not_comparable(self):
        out = brief.build("rag", self.papers, CLUSTERS)
        self.assertTrue(any("HotpotQA" in x and "not directly comparable" in x
                            for x in out["tensions"]))

    def test_no_shared_benchmark_is_a_gap(self):
        papers = [
            paper("a", 0, "A", 0.9, ["HotpotQA"]),
            paper("b", 0, "B", 0.8, ["MuSiQue"]),
            paper("c", 0, "C", 0.7, ["BEIR"]),
        ]
        clusters = [{"id": 0, "label": "retrieval", "size": 3}]
        out = brief.build("rag", papers, clusters)
        self.assertTrue(any("No benchmark is shared" in x for x in out["gaps"]))

    def test_single_paper_is_honest_about_what_it_cannot_say(self):
        out = brief.build("rag", [self.papers[0]], [CLUSTERS[0]])
        self.assertEqual(out["consensus"], [])
        self.assertEqual(out["tensions"], [])
        self.assertTrue(any("Only abstracts were read" in x for x in out["gaps"]))
        self.assertEqual(out["reading_order"], ["a"])

    def test_weak_matches_are_excluded_from_counts_and_reading_order(self):
        papers = self.papers + [paper("w", 3, "Off-topic control", 0.0, weak=True)]
        out = brief.build("retrieval augmented generation", papers, CLUSTERS)
        self.assertIn("5 results: 4 relevant papers", out["overview"])
        self.assertIn("1 weak match excluded", out["overview"])
        self.assertNotIn("w", out["reading_order"])

    def test_next_queries_are_model_free_followups(self):
        out = brief.build("retrieval augmented generation", self.papers, CLUSTERS)
        self.assertEqual(out["next_queries"][0],
                         "retrieval augmented generation dense retrieval")
        self.assertTrue(all(q.startswith("retrieval augmented generation")
                            for q in out["next_queries"]))
        self.assertFalse(any("theme" in q.lower() for q in out["next_queries"]))

    def test_empty_result_is_safe(self):
        out = brief.build("rag", [], [])
        self.assertEqual(out["overview"], "")
        self.assertEqual(out["reading_order"], [])
        self.assertEqual(out["next_queries"], [])
        self.assertEqual(out["mode"], "extractive")


if __name__ == "__main__":
    unittest.main()
