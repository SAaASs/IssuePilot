"""Search LangChain documentation using dense BGE-M3 + sparse BM25 + RRF + reranker.

Needs populated Qdrant collection 'documentation' plus sparse field 'bm25'.
This script NEVER indexes/re-uploads documentation.
Usage:
  python hybrid_search_docs.py
  python hybrid_search_docs.py "How can I create custom tools in Python?"
"""
from __future__ import annotations

import sys

import numpy as np
import torch
from fastembed import SparseTextEmbedding
from qdrant_client import QdrantClient, models
from sentence_transformers import CrossEncoder, SentenceTransformer

QDRANT_URL = "http://localhost:6333"
COLLECTION = "documentation"
SPARSE_NAME = "bm25"
DENSE_MODEL = "BAAI/bge-m3"
SPARSE_MODEL = "Qdrant/bm25"
RERANK_MODEL = "BAAI/bge-reranker-v2-m3"
CANDIDATES_PER_BRANCH = 40
FUSED_CANDIDATES = 40
TOP_K = 5


class HybridDocumentSearcher:
    def __init__(self):
        self.client = QdrantClient(url=QDRANT_URL, timeout=90)
        if not self.client.collection_exists(COLLECTION):
            raise RuntimeError("'documentation' collection not found")
        info = self.client.get_collection(COLLECTION)
        if SPARSE_NAME not in (info.config.params.sparse_vectors or {}):
            raise RuntimeError("BM25 is not configured. Run add_bm25_to_qdrant.py first")

        device = "cuda:0" if torch.cuda.is_available() else "cpu"
        self.dense = SentenceTransformer(DENSE_MODEL, device=device)
        self.dense.max_seq_length = 512
        self.bm25 = SparseTextEmbedding(model_name=SPARSE_MODEL, language="english")
        self.reranker = CrossEncoder(RERANK_MODEL, device=device, max_length=512)
        print("Models loaded on", device)

    def retrieve_dense(self, query: str, limit: int = FUSED_CANDIDATES):
        """For fair baseline evaluation: BGE-M3 dense-only retrieval."""
        dense_vector = self.dense.encode(query, normalize_embeddings=True).tolist()
        return self.client.query_points(
            collection_name=COLLECTION,
            query=dense_vector,
            limit=limit,
            with_payload=True,
        ).points

    def retrieve_hybrid(self, query: str, limit: int = FUSED_CANDIDATES):
        dense_vector = self.dense.encode(query, normalize_embeddings=True).tolist()
        # IMPORTANT: for BM25, query_embed uses 1.0 weights, unlike document embed().
        sparse = next(iter(self.bm25.query_embed(query)))
        if not len(sparse.indices):
            print("No usable BM25 query tokens; falling back to dense retrieval")
            return self.client.query_points(
                collection_name=COLLECTION,
                query=dense_vector,
                limit=limit,
                with_payload=True,
            ).points
        sparse_vector = models.SparseVector(
            indices=sparse.indices.tolist(),
            values=sparse.values.astype(float).tolist(),
        )
        # Default (unnamed) BGE-M3 dense vector: do not set `using` for dense prefetch.
        response = self.client.query_points(
            collection_name=COLLECTION,
            prefetch=[
                models.Prefetch(query=dense_vector, limit=CANDIDATES_PER_BRANCH),
                models.Prefetch(query=sparse_vector, using=SPARSE_NAME,
                                limit=CANDIDATES_PER_BRANCH),
            ],
            query=models.FusionQuery(fusion=models.Fusion.RRF),
            limit=limit,
            with_payload=True,
        )
        return response.points

    def rerank(self, query: str, candidates, top_k: int = TOP_K):
        candidates = [p for p in candidates if (p.payload or {}).get("text")]
        if not candidates:
            return []
        pairs = [(query, p.payload["text"]) for p in candidates]
        scores = np.asarray(self.reranker.predict(
            pairs, batch_size=8, show_progress_bar=False,
            convert_to_numpy=True,
        )).reshape(-1)
        order = np.argsort(-scores)
        return [
            {
                "id": str(candidates[int(i)].id),
                "title": candidates[int(i)].payload.get("title", ""),
                "section": candidates[int(i)].payload.get("section", ""),
                "source": candidates[int(i)].payload.get("source", ""),
                "source_url": candidates[int(i)].payload.get("source_url", ""),
                "text": candidates[int(i)].payload["text"],
                "rerank_score": float(scores[int(i)]),
                # Under RRF this is a *fused ranking score*, NOT cosine similarity.
                "retrieval_score": float(candidates[int(i)].score),
            }
            for i in order[:top_k]
        ]

    def search(self, query: str, hybrid: bool = True, top_k: int = TOP_K):
        candidates = (self.retrieve_hybrid(query) if hybrid
                      else self.retrieve_dense(query))
        return self.rerank(query, candidates, top_k=top_k)


def display(label: str, results):
    print(f"\n{'=' * 25} {label} {'=' * 25}")
    for rank, p in enumerate(results, 1):
        print(f"\n{rank}. Rerank: {p['rerank_score']:.4f} | Retrieval: {p['retrieval_score']:.4f}")
        print("Title:", p["title"], "| Section:", p["section"])
        print("Source:", p["source_url"])
        print(p["text"][:700].replace("\n", " "))


def main():
    queries = [
        'How do I add persistent memory to a LangChain agent using PostgreSQL?',
        'How can I stream LLM responses token by token in LangChain?',
        'How do I implement a RAG pipeline with LangChain and a vector database?',
        'How can I add custom tools to a LangChain agent?',
        'How do I handle tool execution errors in LangGraph?',
        'How can I use structured output with Pydantic models in LangChain?',
        'How do I implement human-in-the-loop approval before an agent executes a tool?',
        'How can I maintain separate conversation histories for multiple users?',
        'How do I connect LangChain to a local Ollama model?',
        'How can I implement semantic search using FAISS in LangChain?',
        'How do I split large PDF documents into chunks while preserving metadata?',
        'How can I add conditional routing between nodes in a LangGraph workflow?',
        'How do I retry failed LLM API requests with exponential backoff?',
        'How can I reduce token usage when processing long conversations?',
        'How do I implement hybrid search combining BM25 and vector similarity?',
        'How can I evaluate a RAG pipeline using LangSmith?',
        'How do I create a multi-agent system with LangGraph?',
        'How can I checkpoint and resume an interrupted LangGraph execution?',
        'How do I retrieve relevant documents while filtering by metadata?',
        'How can I limit the number of tool calls an agent makes during execution?',
    ]
    query = (" ".join(sys.argv[1:]) if len(sys.argv) > 1 else
             "How do I add custom tools to a LangChain agent in Python?")
    searcher = HybridDocumentSearcher()
    # Both pipelines use the SAME reranker so differences are due to retrieval.
    for query in queries:
        hybrid_results = searcher.search(query, hybrid=True)
        print("Query:", query)
        print(hybrid_results[0])


if __name__ == "__main__":
    main()
