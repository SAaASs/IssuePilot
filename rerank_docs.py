
import numpy as np
import torch

from sentence_transformers import SentenceTransformer, CrossEncoder
from qdrant_client import QdrantClient


# ========================================
# 1. Конфигурация
# ========================================

QDRANT_URL = "http://localhost:6333"
COLLECTION = "documentation"

EMBEDDING_MODEL = "BAAI/bge-m3"
RERANKER_MODEL = "BAAI/bge-reranker-v2-m3"

DEVICE = "cuda:0" if torch.cuda.is_available() else "cpu"

CANDIDATE_K = 30
TOP_K = 5


# ========================================
# 2. Загрузка моделей
# ========================================

client = QdrantClient(url=QDRANT_URL)

embedding_model = SentenceTransformer(
    EMBEDDING_MODEL,
    device=DEVICE
)

# Должно совпадать с длиной при индексации.
embedding_model.max_seq_length = 512

reranker = CrossEncoder(
    RERANKER_MODEL,
    device=DEVICE,
    max_length=512
)

print("Device:", DEVICE)
print("Модели загружены")


# ========================================
# 3. Поиск + Reranking
# ========================================

def search_with_rerank(
    query: str,
    candidate_k: int = CANDIDATE_K,
    top_k: int = TOP_K
):
    # Шаг 1. Создаём эмбеддинг запроса
    query_vector = embedding_model.encode(
        query,
        normalize_embeddings=True,
        convert_to_numpy=True
    ).tolist()

    # Шаг 2. Получаем кандидатов из Qdrant
    response = client.query_points(
        collection_name=COLLECTION,
        query=query_vector,
        limit=candidate_k,
        with_payload=True
    )

    candidates = [
        point for point in response.points
        if point.payload and point.payload.get("text")
    ]

    if not candidates:
        return []

    # Шаг 3. Создаём пары:
    # (запрос, найденный документ)
    pairs = [
        (query, point.payload["text"])
        for point in candidates
    ]

    # Шаг 4. Реранкер оценивает пары
    scores = reranker.predict(
        pairs,
        batch_size=8,
        show_progress_bar=False,
        convert_to_numpy=True
    )

    scores = np.asarray(scores).reshape(-1)

    # Шаг 5. Сортируем по reranker score
    sorted_indices = np.argsort(-scores)

    results = []

    for idx in sorted_indices[:top_k]:
        point = candidates[int(idx)]

        results.append({
            "id": str(point.id),
            "text": point.payload["text"],
            "title": point.payload.get("title"),
            "section": point.payload.get("section"),
            "source_url": point.payload.get("source_url"),
            "source": point.payload.get("source"),
            "similarity": float(point.score),
            "rerank_score": float(scores[idx])
        })

    return results


# ========================================
# 4. Проверка
# ========================================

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
for query in queries:
    results = search_with_rerank(
        query=query,
        candidate_k=30,
        top_k=1
    )
    for i, result in enumerate(results, 1):
        print(query)
        print(f"Reranker score:  {result['rerank_score']:.4f}")
        print(f"Title: {result['title']}")
        print(f"Section: {result['section']}")
        print("\nText:")
        print(result["text"][:1200])
