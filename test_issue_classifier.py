import json
import tempfile
import unittest
from contextlib import redirect_stdout
from io import StringIO
from unittest.mock import Mock, patch

import torch

from issue_classifier import IssueClassifier, batch_repository, issue_text, main
import rag_pipeline_sequential as rag


class ClassifierTests(unittest.TestCase):
    def test_training_input(self):
        self.assertEqual(issue_text("Title!", "Trace\n  ABC"), "Title! Trace\n  ABC")
        self.assertEqual(issue_text(None, "  Hello  "), "Hello")
        with self.assertRaises(ValueError):
            issue_text("", "   ")

    def test_checkpoint_required(self):
        with tempfile.TemporaryDirectory() as path, self.assertRaisesRegex(FileNotFoundError, "checkpoint"):
            IssueClassifier(path)

    def test_batch_and_labels(self):
        classifier = IssueClassifier.__new__(IssueClassifier)
        classifier.labels = ["feature", "question", "bug"]
        classifier.device = "cpu"
        classifier.tokenizer = Mock()
        classifier.tokenizer.return_value.to.return_value = {}
        classifier.model = Mock(side_effect=[Mock(logits=torch.tensor([[0., 3., 1.], [1., 0., 5.]])),
                                             Mock(logits=torch.tensor([[8., 4., 1.]]))])
        rows = classifier.predict_batch([{"title": t} for t in ("a", "b", "c")], 2)
        self.assertEqual([r["predicted_label"] for r in rows], ["question", "bug", "feature"])
        for r in rows:
            self.assertAlmostEqual(sum(r["class_probabilities"].values()), 1, places=6)
            self.assertEqual(r["class_probabilities"][r["predicted_label"]], r["confidence"])
        self.assertEqual(classifier.tokenizer.call_args.kwargs["max_length"], 256)
        self.assertTrue(classifier.tokenizer.call_args.kwargs["truncation"])

    def test_repository_excludes_pr_and_limits(self):
        classifier = Mock()
        classifier.predict_batch.side_effect = lambda rows, n: [{"predicted_label":"bug"} for _ in rows]
        issues = [dict(number=i, html_url=str(i)) for i in range(4)]
        issues[0]["pull_request"] = {}
        with patch("issue_classifier.rest_pages", return_value=issues):
            rows = list(batch_repository(classifier, None, "org/repo", 1, 2))
        self.assertEqual([r["issue_number"] for r in rows], [1,2])
        self.assertEqual(classifier.predict_batch.call_count, 2)

    def test_issue_url_cli(self):
        url = "https://github.com/org/repo/issues/1"
        stream = StringIO()
        with (patch("rag_pipeline_sequential.fetch_github_issue", return_value={"title":"T", "body":"B", "url":url}),
              patch("issue_classifier.IssueClassifier") as loader, redirect_stdout(stream)):
            loader.return_value.predict.return_value = {"predicted_label":"bug"}
            main(["--issue-url", url])
        loader.return_value.predict.assert_called_once_with("T", "B")
        self.assertEqual(json.loads(stream.getvalue())["url"], url)

    def test_failed_classifier_stops_before_retrieval(self):
        with (patch.object(rag, "run_worker", side_effect=RuntimeError("missing checkpoint")),
              patch.object(rag, "retrieve_in_subprocess") as lookup):
            with self.assertRaisesRegex(RuntimeError, "missing checkpoint"):
                rag.answer_sequential(rag.RAGSettings(), "Crash", issue_title="Crash")
            lookup.assert_not_called()

    def test_pipeline_order_and_search_independence(self):
        events = []
        seen = []
        cfg = rag.RAGSettings()
        source = rag.Source("S1","Guide","Help","path","https://example.org","A relevant document excerpt.","id")
        found = rag.RAGResult("same query","",cfg.model,[],[source])
        for label in ("bug","feature","question"):
            prediction = dict(predicted_label=label, confidence=.8,
                              class_probabilities={k:(.8 if k==label else .1) for k in ("bug","feature","question")})
            def worker(script, stage, request, timeout):
                events.append(stage)
                if stage == "--_classify_worker":
                    return prediction
                seen.append(json.dumps(request,sort_keys=True))
                if stage == "--_candidate_worker":
                    return {"points":[], "linked":{}}
                return found.to_dict()
            def generate(**kw):
                events.append("ollama")
                return "See the guide [S1]."
            with patch.object(rag,"run_worker",side_effect=worker):
                result = rag.answer_sequential(cfg,"query",issue_title="Crash",issue_body="Stack",generator=generate)
            self.assertEqual(result.to_dict()["predicted_label"],label)
            self.assertEqual(result.citations[0]["url"],source.source_url)
        self.assertEqual(events, ["--_classify_worker","--_candidate_worker","--_rank_worker","ollama"] * 3)
        self.assertEqual(seen[:2], seen[2:4])
        self.assertEqual(seen[:2], seen[4:])


if __name__ == "__main__":
    unittest.main()
