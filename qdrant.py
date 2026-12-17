
import re
import uuid
from pathlib import Path
from urllib.parse import quote

import torch
import yaml
from tqdm.auto import tqdm

from sentence_transformers import SentenceTransformer
from langchain_text_splitters import (
    MarkdownHeaderTextSplitter,
    RecursiveCharacterTextSplitter,
)
from qdrant_client import QdrantClient, models


# ------------------------------
# 1. Конфигурация
# ------------------------------

BASE_DIR = Path(__file__).resolve().parent
DOCS_REPO = BASE_DIR / "langchain-docs"
DOCS_ROOT = DOCS_REPO / "src"

COLLECTION_NAME = "documentation"
QDRANT_URL = "http://localhost:6333"

MODEL_NAME = "BAAI/bge-m3"
CHUNK_SIZE = 350
CHUNK_OVERLAP = 50
EMBEDDING_BATCH_SIZE = 8
UPLOAD_BATCH_SIZE = 64

# ВНИМАНИЕ: True удалит коллекцию перед загрузкой.
RESET_COLLECTION = False

if not DOCS_ROOT.is_dir():
    raise FileNotFoundError(f"Не найдена папка: {DOCS_ROOT}")


# ------------------------------
# 2. Модель и сплиттеры
# ------------------------------

device = "cuda" if torch.cuda.is_available() else "cpu"

embedding_model = SentenceTransformer(
    MODEL_NAME,
    device=device
)

embedding_model.max_seq_length = 512

header_splitter = MarkdownHeaderTextSplitter(
    headers_to_split_on=[
        ("#", "h1"),
        ("##", "h2"),
        ("###", "h3"),
        ("####", "h4"),
    ],
    strip_headers=False
)

text_splitter = RecursiveCharacterTextSplitter.from_huggingface_tokenizer(
    tokenizer=embedding_model.tokenizer,
    chunk_size=CHUNK_SIZE,
    chunk_overlap=CHUNK_OVERLAP,
    separators=[
        "\n\n",
        "\n",
        ". ",
        " ",
        ""
    ]
)


# ------------------------------
# 3. Очистка MDX
# ------------------------------

def clean_mdx(raw_text):
    metadata = {}
    text = raw_text

    # YAML frontmatter: title, description и т.д.
    frontmatter = re.match(
        r"\A---\s*\n(.*?)\n---\s*\n?",
        text,
        flags=re.DOTALL
    )

    if frontmatter:
        try:
            parsed = yaml.safe_load(frontmatter.group(1))
            if isinstance(parsed, dict):
                metadata = parsed
        except yaml.YAMLError:
            pass

        text = text[frontmatter.end():]

    cleaned_lines = []
    in_code = False
    fence_char = None
    fence_len = 0

    for line in text.splitlines():
        stripped = line.strip()

        # Не изменяем содержимое блоков кода.
        fence = re.match(r"^(`{3,}|~{3,})", stripped)

        if fence:
            marker = fence.group(1)

            if not in_code:
                in_code = True
                fence_char = marker[0]
                fence_len = len(marker)
            elif marker[0] == fence_char and len(marker) >= fence_len:
                in_code = False

            cleaned_lines.append(line)
            continue

        if not in_code:
            # Убираем импорт компонентов MDX и однострочные exports.
            if re.match(r"^(import|export)\s", stripped):
                continue

            # Убираем теги JSX-компонентов, сохраняя текст внутри.
            line = re.sub(
                r"</?[A-Z][\w.:-]*(?:\s[^<>]*?)?\s*/?>",
                "",
                line
            )

            # Убираем однострочные комментарии MDX.
            line = re.sub(r"\{/\*.*?\*/\}", "", line)

        cleaned_lines.append(line)

    text = "\n".join(cleaned_lines)

    # Сокращаем чрезмерные пустые интервалы.
    text = re.sub(r"\n{4,}", "\n\n\n", text)

    return text.strip(), metadata


# ------------------------------
# 4. Чтение всех документов
# ------------------------------

files = sorted(
    p for p in DOCS_ROOT.rglob("*")
    if p.is_file() and p.suffix.lower() in {".md", ".mdx"}
)

print(f"Найдено файлов: {len(files)}")

chunks = []

for file_path in tqdm(files, desc="Chunking"):
    try:
        raw = file_path.read_text(encoding="utf-8")
    except UnicodeError:
        print("Пропущен файл:", file_path)
        continue

    text, metadata = clean_mdx(raw)

    if not text:
        continue

    title = str(
        metadata.get("title") or file_path.stem
    )

    sections = header_splitter.split_text(text)

    relative_path = file_path.relative_to(DOCS_REPO).as_posix()

    source_url = (
        "https://github.com/langchain-ai/docs/blob/main/"
        + quote(relative_path, safe="/")
    )

    file_chunks = []

    for section in sections:
        heading_path = " > ".join(
            str(section.metadata[key])
            for key in ["h1", "h2", "h3", "h4"]
            if key in section.metadata
        )

        for part in text_splitter.split_text(section.page_content):

            # Заголовок документа и раздела добавляем к каждому чанку,
            # чтобы поиск учитывал контекст.
            prefix = f"Document: {title}\n"
            if heading_path:
                prefix += f"Section: {heading_path}\n"

            chunk_text = prefix + "\n" + part.strip()

            if len(part.strip()) < 40:
                continue

            file_chunks.append({
                "text": chunk_text,
                "title": title,
                "section": heading_path,
                "source": relative_path,
                "source_url": source_url,
                "repository": "langchain-ai/docs",
                "type": "documentation"
            })

    # Стабильные идентификаторы:
    # повторный запуск обновит существующие точки.
    for i, chunk in enumerate(file_chunks):
        chunk["id"] = str(uuid.uuid5(
            uuid.NAMESPACE_URL,
            f"langchain-ai/docs:{relative_path}:{i}"
        ))

        chunks.append(chunk)

print(f"Создано чанков: {len(chunks)}")

if not chunks:
    raise RuntimeError("Нет чанков для загрузки")


# ------------------------------
# 5. Подключение к Qdrant
# ------------------------------

client = QdrantClient(
    url=QDRANT_URL,
    timeout=120
)

if RESET_COLLECTION and client.collection_exists(COLLECTION_NAME):
    client.delete_collection(COLLECTION_NAME)

if not client.collection_exists(COLLECTION_NAME):
    client.create_collection(
        collection_name=COLLECTION_NAME,
        vectors_config=models.VectorParams(
            size=1024,
            distance=models.Distance.COSINE
        )
    )

print("Коллекция готова:", COLLECTION_NAME)


# ------------------------------
# 6. Эмбеддинги и загрузка
# ------------------------------

for start in tqdm(
    range(0, len(chunks), UPLOAD_BATCH_SIZE),
    desc="Embedding + Upload"
):
    batch = chunks[start:start + UPLOAD_BATCH_SIZE]

    texts = [item["text"] for item in batch]

    embeddings = embedding_model.encode(
        texts,
        batch_size=EMBEDDING_BATCH_SIZE,
        normalize_embeddings=True,
        convert_to_numpy=True,
        show_progress_bar=False
    )

    points = []

    for item, vector in zip(batch, embeddings):
        points.append(
            models.PointStruct(
                id=item["id"],
                vector=vector.tolist(),
                payload={
                    key: value
                    for key, value in item.items()
                    if key != "id"
                }
            )
        )

    client.upload_points(
        collection_name=COLLECTION_NAME,
        points=points,
        batch_size=UPLOAD_BATCH_SIZE,
        parallel=1,
        max_retries=3,
        wait=True
    )


# ------------------------------
# 7. Результат
# ------------------------------

info = client.get_collection(COLLECTION_NAME)

print("\nГотово!")
print("Коллекция:", COLLECTION_NAME)
print("Points:", info.points_count)
print("Статус:", info.status)
