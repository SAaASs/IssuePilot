IssuePilot — MDX parser v2 (LangChain docs)

FILES (place in the same directory as langchain-docs/):
  mdx_parser.py                    Pure Python parser, imported snippets, language branches.
  index_langchain_docs_v2.py       Full replacement dense indexer; uses mdx_parser.py.
  hybrid_search_docs_v2.py         Drop-in update with explicit language/product metadata.
  test_mdx_parser.py              Offline unittest tests; no models or Qdrant needed.

STEP 1 — TEST WITHOUT MODIFYING QDRANT
  python -m unittest -v test_mdx_parser.py
  python mdx_parser.py --repo langchain-docs --file src/oss/langchain/short-term-memory.mdx --language python
  python mdx_parser.py --repo langchain-docs --file src/oss/langgraph/graph-api.mdx --language python

STEP 2 — PREVIEW CHUNKS (loads BGE-M3, no Qdrant writes)
  python index_langchain_docs_v2.py --dry-run

STEP 3 — REBUILD DOCUMENTATION COLLECTION (DESTRUCTIVE TO 'documentation' ONLY)
  BACK UP OR SNAPSHOT THE EXISTING COLLECTION IF YOU NEED TO PRESERVE IT.
  python index_langchain_docs_v2.py --reset
  # If interrupted, resume WITHOUT --reset:
  python index_langchain_docs_v2.py

STEP 4 — REBUILD BM25 AFTER DENSE INDEXING
  python add_bm25_to_qdrant.py --rebuild

STEP 5 — SEARCH AND EVALUATE
  # Copy bundled hybrid_search_docs_v2.py over your existing file.
  python hybrid_search_docs_v2.py "How can I add short-term memory to a LangChain agent?" --language python
  # Old synthetic dataset point IDs refer to the old index: regenerate before ChunkHit.
  python generate_synthetic_retrieval_v3.py --model glm-4.7-flash --count 20 --out synthetic_eval_mdx_v2
  # evaluate_synthetic_retrieval.py defaults to --out synthetic_eval; override if supported.

PARSER LIMITATIONS
  No JavaScript execution or general JSX component rendering.
  Only simple local default imports from '/snippets/*.mdx' expanded, where used as standalone <Component /> tags.
  Unresolved snippet references are reported in langchain_docs_mdx_parse_report.json.
  For large fenced code blocks, chunks are split by lines with fences repeated; the
  initial and final fragments might not be directly executable in isolation.
  Paragraphs outside language-specific tabs are shared with both variants.
