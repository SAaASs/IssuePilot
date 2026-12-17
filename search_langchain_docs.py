"""Search documents already indexed in Qdrant; does NOT re-index/upload."""
import torch
from sentence_transformers import SentenceTransformer
from qdrant_client import QdrantClient

QDRANT_URL = 'http://localhost:6333'
COLLECTION = 'documentation'
MODEL_NAME = 'BAAI/bge-m3'


def main():
    client = QdrantClient(url=QDRANT_URL)
    model = SentenceTransformer(
        MODEL_NAME,
        device='cuda:0' if torch.cuda.is_available() else 'cpu'
    )
    model.max_seq_length = 512

    query = 'How do I add conversation memory to a LangChain agent?'
    query_vector = model.encode(query, normalize_embeddings=True).tolist()
    result = client.query_points(
        collection_name=COLLECTION,
        query=query_vector,
        limit=10,
        with_payload=True
    )
    for position, point in enumerate(result.points, 1):
        payload = point.payload or {}
        print(f'\n{position}. Similarity: {point.score:.3f}')
        print('Source:', payload.get('source_url'))
        print('Section:', payload.get('section'))
        print(payload.get('text', '')[:700])


if __name__ == '__main__':
    main()
