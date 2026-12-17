"""Compatibility entry for callers of the former sequential RAG module."""
import sys

import rag_pipeline

if __name__ == "__main__":
    rag_pipeline.cli()
else:
    # Preserve a single module for callers that inject a searcher or generator.
    sys.modules[__name__] = rag_pipeline
