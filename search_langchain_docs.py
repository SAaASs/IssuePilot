"""Search documents already indexed in Qdrant; does NOT re-index/upload."""
from hybrid_search_docs import HybridDocumentSearcher


def main():
    searcher = HybridDocumentSearcher(dense_only=True, load_reranker=False)
    query = "How do I add conversation memory to a LangChain agent?"
    result = searcher.retrieve(query, mode="dense", limit=10)
    for position, point in enumerate(result.points, 1):
        payload = point.payload or {}
        print(f'\n{position}. Similarity: {point.score:.3f}')
        print('Source:', payload.get('source_url'))
        print('Section:', payload.get('section'))
        print(payload.get('text', '')[:700])


if __name__ == '__main__':
    main()
