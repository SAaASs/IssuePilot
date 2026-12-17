from qdrant_client import QdrantClient

client = QdrantClient(url="http://localhost:6333")

# Получаем список всех коллекций
collections = client.get_collections().collections

# Удаляем каждую коллекцию
for collection in collections:
    client.delete_collection(collection_name=collection.name)
    print(f"Удалена коллекция: {collection.name}")

# Проверяем результат
print(client.get_collections())