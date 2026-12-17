import unittest
from unittest.mock import Mock, patch

import numpy as np
import requests
from qdrant_client import QdrantClient

from github_issues import closing_pr, graphql, issue_pages, repository_name
from index_github_issues import COLLECTIONS, sync
from issue_text import extract_body


def issue(closer=None):
    return dict(id="I_sample", number=19, title="Parser crashes", body="A blank row crashes the parser.",
                url="https://github.com/acme/parser/issues/19", createdAt="2026-01-01T00:00:00Z",
                timelineItems={"nodes": [{"closer": closer}]})


class GitHubIssuesTest(unittest.TestCase):
    def test_extract(self):
        body = """<!-- instructions -->
### Description
Parser crashes on startup.
- [x] I checked for duplicates
### Environment
Python 3
### Logs
```python
Traceback (most recent call last):
  File "main.py", line 7
ValueError: empty
```
### Proposed solution
Return early.
"""
        problem, trace = extract_body(body)
        self.assertEqual(problem, "Parser crashes on startup.")
        self.assertEqual(trace.splitlines()[-1], "ValueError: empty")
        self.assertIn('  File "main.py", line 7', trace)

    def test_url(self):
        self.assertEqual(repository_name("https://github.com/acme/parser.git/"), "acme/parser")
        with self.assertRaises(ValueError):
            repository_name("https://github.com.example/acme/parser")

    @patch("github_issues.graphql")
    def test_pages(self, api):
        api.side_effect = [
            {"repository": {"nameWithOwner": "A/B", "isPrivate": False, "issues": {
                "nodes": [number], "pageInfo": {"hasNextPage": more, "endCursor": "next"}}}}
            for number, more in [(1, True), (2, False)]
        ]
        self.assertEqual(list(issue_pages(None, "a/b")), [("A/B", [1]), ("A/B", [2])])
        self.assertEqual(api.call_args.args[2]["cursor"], "next")

    @patch("github_issues.time.sleep")
    def test_rate_limit(self, sleep):
        limited = requests.Response()
        limited.status_code = 429
        limited.headers["Retry-After"] = "7"
        session = Mock()
        session.post.side_effect = [limited, Mock(ok=True, status_code=200, json=lambda: {"data": {}})]
        self.assertEqual(graphql(session, "", {}), {})
        sleep.assert_called_once_with(7)

    def test_closure(self):
        self.assertIsNone(closing_pr(None, issue()))
        self.assertIsNone(closing_pr(None, issue(dict(__typename="PullRequest", merged=False))))
        commit = dict(__typename="Commit", id="C_1", oid="abc")
        prs = [dict(merged=True, url="unrelated", mergeCommit={"oid": "other"}),
               dict(merged=True, url="match", mergeCommit={"oid": "abc"})]
        with patch("github_issues.graphql", return_value={"node": {"associatedPullRequests": {
                "nodes": prs, "pageInfo": {"hasNextPage": False}}}}):
            self.assertEqual(closing_pr(None, issue(commit)), "match")

    @patch("index_github_issues.issue_pages")
    def test_sync_and_reconcile(self, pages):
        client = QdrantClient(":memory:")
        self.addCleanup(client.close)
        dense, sparse = Mock(), Mock()
        dense.get_sentence_embedding_dimension.return_value = 3
        dense.tokenizer.side_effect = lambda text, **kw: {"input_ids": text.split()}
        dense.encode.side_effect = lambda texts, **kw: np.ones((len(texts), 3))
        lexical = Mock(indices=np.array([1]), values=np.array([1.0]))
        sparse.embed.side_effect = lambda texts: [lexical] * len(texts)
        repository = "acme/parser"
        record = issue(dict(__typename="PullRequest", merged=True, url="https://github.com/acme/parser/pull/21"))
        record["body"] += "\n\nValueError: empty"
        pages.return_value = [(repository, [record])]
        resolved, unconfirmed = COLLECTIONS["resolved"], COLLECTIONS["unconfirmed"]
        sync(None, repository, client, dense, sparse, include_solutions=False)
        sync(None, repository, client, dense, sparse, include_solutions=False)
        self.assertEqual(dense.encode.call_count, 1)
        points, _ = client.scroll(resolved, with_vectors=True)
        self.assertEqual(len(points), 2)
        self.assertIn("bm25", points[0].vector)
        self.assertEqual(points[0].payload["issue_number"], 19)
        record.update(issue())
        sync(None, repository, client, dense, sparse, include_solutions=False)
        self.assertEqual(client.count(resolved).count, 0)
        self.assertEqual(client.count(unconfirmed).count, 1)
        pages.return_value = [(repository, [])]
        sync(None, repository, client, dense, sparse, include_solutions=False)
        self.assertEqual(client.count(unconfirmed).count, 0)


if __name__ == "__main__":
    unittest.main()
