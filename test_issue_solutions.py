import unittest
from unittest.mock import Mock, patch

import numpy as np
from qdrant_client import QdrantClient, models

from hybrid_search_docs_v2 import HybridDocumentSearcher
from index_github_issues import sync
from issue_solutions import RESOLVED, SOLUTIONS, solution_id, solution_sections
from rag_pipeline_sequential import RAGPipeline, RAGSettings, format_context, render_markdown, select_sources
from test_github_issues import issue


class IssueSolutionsTest(unittest.TestCase):
    def setUp(self):
        self.client = QdrantClient(":memory:")
        self.addCleanup(self.client.close)
        self.dense, self.bm25 = Mock(), Mock()
        self.dense.get_sentence_embedding_dimension.return_value = 3
        self.dense.tokenizer.side_effect = lambda text, **kw: {"input_ids": text.split()}
        self.dense.encode.side_effect = lambda texts, **kw: np.ones((len(texts), 3))
        lexical = Mock(indices=np.array([1]), values=np.array([1.0]))
        self.bm25.embed.side_effect = lambda texts: [lexical] * len(texts)
        self.pr_url = "https://github.com/acme/fork/pull/21"
        self.issue = issue(dict(__typename="PullRequest", merged=True, url=self.pr_url))
        self.comment = {"id": 33, "body": "Maybe changing the delimiter would help."}
        self.next = "https://api.github.com/repos/acme/fork/issues/21/comments?page=2"
        self.session = Mock()
        self.session.get.side_effect = self.response
        self.pages = patch("index_github_issues.issue_pages", return_value=[("acme/parser", [self.issue])])
        self.pages.start()
        self.addCleanup(self.pages.stop)

    def response(self, url, **kwargs):
        links = {}
        if url.endswith("/pulls/21"):
            data = dict(merged=True, merge_commit_sha="abc123", title="Skip empty rows",
                        body="## Root cause\nEmpty rows have no fields.\n\nSkip empty rows before indexing.",
                        changed_files=1, base={"repo": {"private": False}})
        elif url.endswith("/files"):
            data = [dict(filename="parser.py", additions=1, deletions=0, patch="+    if not row: continue")]
        elif url.endswith("/issues/21/comments"):
            data = []
            links = {"next": {"url": self.next}}
        elif url == self.next:
            data = [self.comment] if self.comment else []
        else:
            self.assertTrue(url.endswith(("/pulls/21/comments", "/pulls/21/reviews")))
            data = []
        return Mock(ok=True, status_code=200, json=lambda: data, links=links)

    def sync(self):
        return sync(self.session, "acme/parser", self.client, self.dense, self.bm25, include_solutions=True)

    def test_import_update_and_reopen(self):
        self.sync()
        calls = self.dense.encode.call_count
        self.sync()
        self.assertEqual(self.dense.encode.call_count, calls)
        records, _ = self.client.scroll(SOLUTIONS, limit=20)
        by_kind = {r.payload["evidence_type"]: r.payload for r in records}
        self.assertEqual(set(by_kind), {"merged_fix", "merged_diff", "pr_description", "discussion"})
        summary = by_kind["merged_fix"]
        self.assertIn("Empty rows have no fields", summary["text"])
        self.assertIn("Skip empty rows before indexing", summary["text"])
        self.assertEqual((summary["repository"], summary["issue_number"], summary["issue_url"],
                          summary["pr_number"], summary["pr_url"], summary["commit_sha"]),
                         ("acme/parser", 19, self.issue["url"], 21, self.pr_url, "abc123"))
        self.assertIn("+    if not row", by_kind["merged_diff"]["text"])
        self.comment = None
        self.sync()
        self.assertEqual(self.client.count(SOLUTIONS).count, 3)
        self.issue["timelineItems"]["nodes"] = [{"closer": None}]
        self.session.get.reset_mock()
        self.sync()
        self.session.get.assert_not_called()
        self.assertEqual(self.client.count(SOLUTIONS).count, 0)

    def test_failed_page_preserves_existing_index(self):
        self.sync()
        self.session.get.side_effect = RuntimeError("interrupted PR page")
        with self.assertRaisesRegex(RuntimeError, "interrupted"):
            self.sync()
        self.assertEqual(self.client.count(SOLUTIONS).count, 4)

    def test_unmerged_pr_has_no_solution(self):
        response = Mock(ok=True, status_code=200, json=lambda: {"merged": False})
        self.session.get.side_effect = None
        self.session.get.return_value = response
        self.assertEqual(list(solution_sections(self.session, self.issue, self.pr_url)), [])
        self.session.get.assert_called_once()

    def test_no_description_and_partial_diff(self):
        def partial(url, **kwargs):
            response = self.response(url, **kwargs)
            data = response.json()
            if url.endswith("/pulls/21"):
                data.update(body="", changed_files=3)
            if url.endswith("/files"):
                data[0].pop("patch")
            return response
        self.session.get.side_effect = partial
        sections = list(solution_sections(self.session, self.issue, self.pr_url))
        summary = sections[0][-1]
        self.assertIn("Not stated explicitly", summary)
        self.assertIn("partial patch", summary)
        self.assertNotIn("Maybe changing", summary)
        self.assertTrue(any(kind == "discussion" for _, _, kind, _, _ in sections))

    def test_linked_source_fits_context_budget(self):
        cfg = RAGSettings(max_context_chars=1400)
        row = dict(id="1", text="fix description " * 300, title="Example",
                   source=self.pr_url, source_url=self.pr_url + "/files",
                   pr_url=self.pr_url, issue_url=self.issue["url"], commit_sha="a" * 40,
                   evidence_type="merged_diff")
        selected = select_sources([row], cfg)
        self.assertEqual(len(selected), 1)
        self.assertLessEqual(len(format_context(selected)), cfg.max_context_chars)

    def test_hybrid_retrieval_and_citations(self):
        self.sync()
        self.client.create_collection("documentation",
            vectors_config=models.VectorParams(size=3, distance=models.Distance.COSINE),
            sparse_vectors_config={"bm25": models.SparseVectorParams(modifier=models.Modifier.IDF)})
        sparse = models.SparseVector(indices=[1], values=[1.0])
        self.client.upsert("documentation", [models.PointStruct(id=1, vector={"": [1., 1., 1.], "bm25": sparse},
            payload=dict(title="Parser manual", text="Empty records are optional in a parser input file.",
                         source="parser.md", source_url="https://example.com/parser"))])
        searcher = HybridDocumentSearcher.__new__(HybridDocumentSearcher)
        searcher.collections = ["documentation", RESOLVED, SOLUTIONS]
        searcher.client = self.client
        searcher.vectors = Mock(return_value=([1., 1., 1.], sparse))
        searcher.reranker = Mock()
        searcher.reranker.predict.side_effect = lambda pairs, **kw: [
            0.99 if "Description" in text else 0.85 if "manual" in text or "optional" in text else 0.1
            for _, text in pairs]
        # Exclude the summary from direct vector hits to exercise the exact Issue -> PR lookup.
        original = searcher.retrieve
        anchor = solution_id(self.issue["url"], self.pr_url)
        def direct_hits(*args):
            return [point for point in original(*args) if str(point.id) != anchor]
        searcher.retrieve = Mock(side_effect=direct_hits)
        generator = Mock(return_value="The earlier fix skipped blank rows [S2].")
        rag = RAGPipeline(RAGSettings(top_k=3), searcher=searcher, generator=generator)
        result = rag.answer("Empty rows crash the parser")
        self.assertEqual([s.evidence_type for s in result.sources], ["resolved_issue", "merged_fix", "documentation"])
        self.assertEqual(result.citations[0]["pr_url"], self.pr_url)
        self.assertIn(self.issue["url"], render_markdown(result))
        self.assertIn("Evidence: merged_fix", generator.call_args.kwargs["user_prompt"])
        searcher.vectors.assert_called_once()


if __name__ == "__main__":
    unittest.main()
