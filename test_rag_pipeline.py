"""Unit tests for IssuePilot RAG without Qdrant, Ollama, or model downloads."""
from __future__ import annotations

import unittest
from unittest.mock import Mock

from rag_pipeline import (
    RAGPipeline, RAGSettings, ask_ollama, build_retrieval_query,
    extract_citations, fetch_github_issue, format_context, select_sources,
)


class FakeSearcher:
    def __init__(self, rows):
        self.rows = rows
        self.kwargs = None
    def search(self, query, **kwargs):
        self.kwargs = (query, kwargs)
        return self.rows


class TestRAGPipeline(unittest.TestCase):
    def setUp(self):
        self.cfg = RAGSettings(top_k=2, candidate_k=10)
        self.rows = [
            {"id": "id1", "source": "docs/memory.md", "source_url": "https://github.com/org/repo/blob/x/docs/memory.md",
             "title": "Memory", "section": "Usage", "text": "Configure a persistent checkpointer when creating the agent. " * 9,
             "language": "python", "rerank_score": 0.95, "retrieval_score": 0.6},
            {"id": "id2", "source": "docs/tools.md", "source_url": "https://github.com/org/repo/blob/x/docs/tools.md",
             "title": "Tools", "section": "Custom", "text": "Pass tools=[my_tool] to create_agent. " * 12,
             "language": "python", "rerank_score": 0.8, "retrieval_score": 0.5},
        ]

    def test_complete_rag(self):
        searcher = FakeSearcher(self.rows)
        seen = {}
        def fake_generator(**kwargs):
            seen.update(kwargs)
            return "Use a persistent checkpointer [S1] and pass tools explicitly [S2]."
        p = RAGPipeline(self.cfg, searcher=searcher, generator=fake_generator)
        result = p.answer("How can I persist conversations?")
        self.assertEqual([x['marker'] for x in result.citations], ["S1", "S2"])
        self.assertEqual(len(result.sources), 2)
        self.assertIn('checkpointer', seen['user_prompt'])
        self.assertTrue('UNTRUSTED' in seen['system_prompt'] or 'UNTRUSTED' in seen['system_prompt'].upper())
        self.assertEqual(searcher.kwargs[1]['mode'], 'hybrid')
        self.assertTrue('docs/memory.md' in result.to_dict()['sources'][0]['source'])

    def test_invalid_citation(self):
        src = select_sources(self.rows, self.cfg)
        citations, warnings = extract_citations("Details [S1], irrelevant [S9]", src)
        self.assertEqual(len(citations), 1)
        self.assertTrue(warnings)

    def test_sources_only(self):
        p = RAGPipeline(self.cfg, searcher=FakeSearcher(self.rows), generator=lambda **kwargs: self.fail('Must not run Ollama'))
        result = p.answer('query', sources_only=True)
        self.assertEqual(result.answer, '')
        self.assertEqual(len(result.sources), 2)

    def test_zero_sources(self):
        p = RAGPipeline(self.cfg, searcher=FakeSearcher([]), generator=lambda **kwargs: self.fail('No Ollama'))
        result = p.answer('query')
        self.assertIn('Не найдено', result.answer)
        self.assertEqual(result.citations, [])

    def test_issue_query_and_body(self):
        question = build_retrieval_query('', issue_title='Broken memory', issue_body='Steps to reproduce\nTypeError: nope\nfoo'*500, limit=1200)
        self.assertIn('Broken memory', question)
        self.assertIn('TypeError', question)
        self.assertLessEqual(len(question), 1200)

    def test_diversity_and_budget(self):
        rows = [self.rows[0], dict(self.rows[0], id='id3', text='Other code details ' * 15), self.rows[1]]
        src = select_sources(rows, self.cfg)
        self.assertEqual([x.source for x in src], ['docs/memory.md', 'docs/tools.md'])

    def test_empty_ollama(self):
        sess = Mock()
        response = Mock()
        response.json.return_value = {"message": {"content": "", "thinking": "hello"}, "done_reason": "stop", "eval_count": 95}
        sess.post.return_value = response
        with self.assertRaisesRegex(RuntimeError, 'пустой'):
            ask_ollama(model='x', base_url='http://localhost:11434', system_prompt='sys', user_prompt='user', temperature=.1, num_predict=400, num_ctx=8192, timeout=5, session=sess)
        self.assertFalse(sess.post.call_args.kwargs['json']['think'])

    def test_ollama_content(self):
        sess = Mock()
        response = Mock()
        response.json.return_value = {"message": {"content": "Answer [S1]."}, "done_reason": "stop"}
        sess.post.return_value = response
        result = ask_ollama(model='x', base_url='http://localhost:11434', system_prompt='sys', user_prompt='user', temperature=.1, num_predict=400, num_ctx=8192, timeout=5, session=sess)
        self.assertEqual(result, 'Answer [S1].')

    def test_invalid_external_github_url(self):
        for url in ['http://github.com/foo/bar/issues/3', 'https://example.com/foo/bar/issues/3', 'https://github.com/foo/bar/pull/2', 'https://github.com@evil.com/foo/bar/issues/3']:
            with self.assertRaises(ValueError):
                fetch_github_issue(url)

    def test_github_issue_fetch(self):
        sess = Mock()
        response = Mock()
        response.json.return_value = {'title':'Bug', 'body':'broken', 'html_url': 'https://github.com/org/repo/issues/1'}
        sess.get.return_value = response
        data = fetch_github_issue('https://github.com/org/repo/issues/1', session=sess)
        self.assertEqual(data['repository'], 'org/repo')
        self.assertEqual(data['title'], 'Bug')
        self.assertIn('api.github.com', sess.get.call_args.args[0])


if __name__ == '__main__':
    unittest.main()
