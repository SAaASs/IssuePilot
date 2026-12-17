"""Run the original dense reranking demo on the shared evaluation queries."""
import json
from pathlib import Path

from hybrid_search_docs import HybridDocumentSearcher


def search_with_rerank(query: str, candidate_k: int = 30, top_k: int = 5, *, searcher=None):
    if searcher is None:
        searcher = HybridDocumentSearcher(dense_only=True)
    candidates = searcher.retrieve(query, mode="dense", limit=candidate_k)
    return searcher.rerank(query, candidates, top_k=top_k)


def main():
    queries = json.loads(Path(__file__).with_name("retrieval_queries_20.json").read_text("utf-8"))
    searcher = HybridDocumentSearcher(dense_only=True)
    for item in queries:
        query = item["query"]
        for row in search_with_rerank(query, top_k=1, searcher=searcher):
            print(query)
            print(f"Reranker score: {row['rerank_score']:.4f}")
            print(row["title"], row["section"], row["text"][:1200], sep="\n")


if __name__ == "__main__":
    main()
