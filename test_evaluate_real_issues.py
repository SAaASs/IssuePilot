import csv
import json
import tempfile
import unittest
from pathlib import Path
from unittest.mock import Mock, patch

from qdrant_client import QdrantClient, models

import evaluate_real_issues as ev
from hybrid_search_docs_v2 import HybridDocumentSearcher, historical_filter
from issue_solutions import RESOLVED, SOLUTIONS, solution_id


def fixture():
    return dict(repository="org/app", issue_number=17, issue_url="https://github.com/org/app/issues/17",
                created_at="2025-01-01T00:00:00Z", title="Empty input", description="Parser fails on an empty row",
                traceback="ValueError: no fields", pr_url="https://github.com/org/app/pull/42", commit_sha="abcdef123",
                merged_at="2025-01-03T00:00:00Z",
                reference=[dict(kind="merged_diff", section="parser.py", text="SECRET REFERENCE PATCH", url="pr")])


def scores(n):
    return {key: {"score": n, "reason": "Evidence checked"} for key in ev.CRITERIA}


class RealEvaluationTest(unittest.TestCase):
    def test_dataset_original_content_and_confirmed_closure(self):
        case = fixture()
        issue = dict(title="later title", number=17, body=case["description"]+"\n\n"+case["traceback"],
                     createdAt=case["created_at"], lastEditedAt=None, firstRename={"nodes": [{"previousTitle":"original"}]},
                     url=case["issue_url"], timelineItems={"nodes": [{"closer": {
                         "__typename":"PullRequest", "merged":True, "url":case["pr_url"]}}]})
        manual = dict(issue, timelineItems={"nodes":[]})
        edited = dict(issue, lastEditedAt=case["merged_at"])
        ref = [(dict(commit_sha=case["commit_sha"], merged_at=case["merged_at"], pr_number=42,
                     pr_created_at="2025-01-02T00:00:00Z"), "File", "merged_diff", "pr", "actual patch")]
        with (patch.object(ev, "issue_pages", return_value=[("org/app", [manual, edited, issue])]),
              patch.object(ev, "solution_sections", return_value=ref) as fetch):
            cases = ev.collect_cases(None, "org/app", 3)
        fetch.assert_called_once()
        self.assertEqual(len(cases), 1)
        self.assertEqual(cases[0]["title"], "original")
        self.assertEqual(cases[0]["traceback"], case["traceback"])

    def test_gold_only_sent_to_judge(self):
        case = fixture()
        with patch.object(ev, "answer_sequential") as run:
            ev.generate(case, ev.RAGSettings())
        cfg = run.call_args.args[0]
        self.assertEqual(cfg.holdout["issue_number"], 17)
        self.assertNotIn("SECRET", repr(run.call_args))
        with patch.object(ev, "ask_ollama", return_value=json.dumps(scores(3))) as ollama:
            self.assertEqual(ev.judge(case, {"answer":"candidate", "sources":[]}, cfg, "judge"), scores(3))
        self.assertIn("SECRET REFERENCE PATCH", ollama.call_args.kwargs["user_prompt"])
        for invalid in [None, {}, dict(scores(1), alignment={"score":True, "reason":"x"})]:
            with self.assertRaises(ValueError):
                ev.validate_scores(invalid)

    def test_filtered_qdrant_all_modes_and_exact_partner(self):
        case = fixture()
        client = QdrantClient(":memory:")
        self.addCleanup(client.close)
        search = HybridDocumentSearcher.__new__(HybridDocumentSearcher)
        search.collection = "documentation"
        search.collections = ["documentation", RESOLVED, SOLUTIONS]
        search.client = client
        search.query_filter = historical_filter(dict(case, cutoff=10))
        sparse = models.SparseVector(indices=[7], values=[1.0])
        search.vectors = Mock(return_value=([1.,0.], sparse))
        search.reranker = Mock()
        search.reranker.predict.side_effect = lambda pairs, **kw: [0.8] * len(pairs)
        for name in search.collections:
            client.create_collection(name, vectors_config=models.VectorParams(size=2, distance=models.Distance.COSINE),
                                     sparse_vectors_config={"bm25":models.SparseVectorParams(modifier=models.Modifier.IDF)})
        def point(name, pid, **payload):
            client.upsert(name, [models.PointStruct(id=pid, vector={"":[1.,0.], "bm25":sparse},
                payload={"text":str(pid), "source":str(pid), **payload})])
        point("documentation", 1, available_ts=5)
        point("documentation", 2, available_ts=10)
        point("documentation", 3)
        point(RESOLVED, 4, available_ts=1, url=case["issue_url"], linked_pr=case["pr_url"])
        point(RESOLVED, 5, available_ts=1, url="similar", linked_pr="another")
        point(SOLUTIONS, solution_id("similar","another"), available_ts=12)
        point(SOLUTIONS, 6, available_ts=1, pr_url=case["pr_url"])
        point(SOLUTIONS, 7, available_ts=1, commit_sha=case["commit_sha"])
        for mode in ("dense", "sparse", "hybrid"):
            self.assertEqual({r["id"] for r in search.search("query", mode=mode)}, {"1", "5"})
        self.assertEqual(client.count(SOLUTIONS).count, 3)

    def test_resume_manual_metrics_and_exports(self):
        case = fixture()
        rag = dict(answer="<script>alert(1)</script>", sources=[
            dict(marker="S1", source_url="wrong", evidence_type="documentation", text="one"),
            dict(marker="S2", source_url="right", evidence_type="documentation", text="two")])
        with tempfile.TemporaryDirectory() as tmp:
            out = Path(tmp)
            ev.save_json(out/"dataset.json", dict(repository="org/app", limit=1, protocol=ev.PROTOCOL, cases=[case]))
            args = ["--repository","https://github.com/org/app","--output-dir",tmp,"--limit","1","--top-k","2"]
            with (patch.object(ev, "generate", return_value=rag) as generate,
                  patch.object(ev, "judge", side_effect=[ValueError("malformed"), scores(2)]) as judge):
                self.assertEqual(ev.main(args), 1)
                self.assertEqual(ev.main(args), 0)
                self.assertEqual(ev.main(args), 0)
                generate.assert_called_once()
                self.assertEqual(judge.call_count, 2)
            self.assertIsNone(ev.read_json(out/"results.json")["metrics"]["mrr_at_k"])
            ev.save_json(out/"review.json", {case["issue_url"]:dict(scores=scores(4), qrels_verified=True,
                                                                   relevant_urls=["right"])})
            self.assertEqual(ev.main(args+["--report-only"]), 0)
            data = ev.read_json(out/"results.json")
            self.assertEqual(data["metrics"]["mrr_at_k"], .5)
            self.assertEqual(data["metrics"]["hit_at_k"], 1.)
            self.assertEqual(data["metrics"]["correct_fraction"], 1.)
            self.assertEqual(data["tests"][0]["judge"], scores(2))
            self.assertEqual(data["metrics"]["mean_quality"], 4)
            self.assertNotIn("<script>", (out/"report.html").read_text(encoding="utf-8"))
            with (out/"results.csv").open(encoding="utf-8", newline="") as stream:
                self.assertEqual(next(csv.DictReader(stream))["answer"], rag["answer"])


if __name__ == "__main__":
    unittest.main()
