"""Run with: python -m unittest -v test_mdx_parser.py"""
import tempfile
import unittest
from pathlib import Path

from mdx_parser import MdxParser


class MdxParserTests(unittest.TestCase):
    def setUp(self):
        self.tempdir = tempfile.TemporaryDirectory()
        self.repo = Path(self.tempdir.name)
        (self.repo / 'src/oss/langchain').mkdir(parents=True)
        (self.repo / 'src/snippets/code-samples').mkdir(parents=True)
        self.addCleanup(self.tempdir.cleanup)

    def put(self, path: str, text: str):
        p = self.repo / path
        p.parent.mkdir(parents=True, exist_ok=True)
        p.write_text(text, encoding='utf-8')

    def test_imported_snippet_in_python_and_javascript_tabs(self):
        self.put('src/snippets/code-samples/postgres-py.mdx', '''```python
from langgraph.store.postgres import PostgresStore
store = PostgresStore.from_conn_string(DB_URI)
```
''')
        self.put('src/snippets/code-samples/postgres-js.mdx', '''```typescript
const store = new PostgresStore({ connectionString: uri });
```
''')
        self.put('src/oss/langchain/memory.mdx', '''---
title: Memory
---
import PostgresPy from '/snippets/code-samples/postgres-py.mdx';
import PostgresJs from '/snippets/code-samples/postgres-js.mdx';
# Memory
Short introduction shared by all languages.
## PostgreSQL
Configure persistent storage.
:::python
<PostgresPy />
:::
:::js
<PostgresJs />
:::
To finish, configure the agent.
''')
        parser = MdxParser(self.repo)
        result = parser.parse('src/oss/langchain/memory.mdx')
        section = [s for s in result if s.heading == 'Memory > PostgreSQL']
        self.assertEqual({s.language for s in section}, {'python','javascript'})
        py = next(s.text for s in section if s.language == 'python')
        js = next(s.text for s in section if s.language == 'javascript')
        self.assertIn('PostgresStore.from_conn_string', py)
        self.assertIn('To finish', py)
        self.assertIn('Configure persistent', js)
        self.assertNotIn('new PostgresStore', py)
        self.assertNotIn('from_conn_string', js)
        self.assertNotIn(':::python', py)
        self.assertNotIn('<PostgresPy />', py)
        self.assertEqual(parser.stats.inlined_snippets,
                         {'src/snippets/code-samples/postgres-py.mdx',
                          'src/snippets/code-samples/postgres-js.mdx'})

    def test_code_fence_heading_is_not_a_section(self):
        self.put('src/oss/langchain/example.mdx', '''## Example
```python
# A code comment, not a header
import package
print('ok')
```
## Next
prose
''')
        result = MdxParser(self.repo).parse('src/oss/langchain/example.mdx')
        self.assertEqual([r.heading for r in result], ['Example', 'Next'])
        self.assertEqual(result[0].language, 'python')
        self.assertIn('import package', result[0].text)

    def test_jsx_ui_wrapper_keeps_prose(self):
        self.put('src/oss/langchain/example.mdx', '''# Title
<Info>Do not lose the explanation</Info>
:::note
Read the warning.
:::
''')
        result = MdxParser(self.repo).parse('src/oss/langchain/example.mdx')
        self.assertIn('Do not lose', result[0].text)
        self.assertIn('Read the warning', result[0].text)
        self.assertNotIn(':::note', result[0].text)

    def test_rejects_paths_outside_repo(self):
        parser = MdxParser(self.repo)
        self.assertEqual(parser.parse('../private.mdx'), [])
        self.assertIn('../private.mdx', parser.stats.unresolved_snippets)

    def test_unresolved_code_reference_visible(self):
        self.put('src/oss/langchain/example.mdx', '''import NotFound from '/snippets/unknown.mdx';
# Example
Valid prose.
:::python
<NotFound />
:::
''')
        parser = MdxParser(self.repo)
        data = parser.parse('src/oss/langchain/example.mdx')
        self.assertIn('src/snippets/unknown.mdx', parser.stats.unresolved_snippets)
        self.assertTrue(any('Code snippet unavailable' in r.text for r in data))

    def test_plain_markdown_kept_once(self):
        self.put('src/oss/langchain/plain.md', '# Overview\nRegular markdown text.\n')
        data = MdxParser(self.repo).parse('src/oss/langchain/plain.md')
        self.assertEqual(len(data), 1)
        self.assertEqual(data[0].language, 'any')

    def test_expansion_does_not_replace_component_inside_code_fence(self):
        self.put('src/snippets/code-samples/something-py.mdx','```python\nprint(1)\n```')
        self.put('src/oss/langchain/example.mdx', '''import Example from '/snippets/code-samples/something-py.mdx';
# Intro
```mdx
<Example />
```
:::python
<Example />
:::
''')
        data = MdxParser(self.repo).parse('src/oss/langchain/example.mdx')
        self.assertIn('<Example />', '\n'.join(x.text for x in data))
        self.assertIn('print(1)', '\n'.join(x.text for x in data))


if __name__ == '__main__':
    unittest.main()
