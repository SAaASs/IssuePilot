"""Index local LangChain MD/MDX docs into Qdrant using BGE-M3.

Run from the folder containing langchain-docs/:
    python index_langchain_docs.py
    python index_langchain_docs.py --reset   # deletes ONLY the documentation collection

On interruption, run again without --reset to resume from the checkpoint.
This script does not run when imported by another Python module.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import logging
import re
import subprocess
import time
import uuid
from collections import Counter
from pathlib import Path
from urllib.parse import quote

import numpy as np
import torch
import yaml
from qdrant_client import QdrantClient, models
from sentence_transformers import SentenceTransformer
from tqdm.auto import tqdm


BASE = Path(__file__).resolve().parent
DOCS_REPO = BASE / "langchain-docs"
DOCS_ROOT = DOCS_REPO / "src"
COLLECTION = "documentation"
QDRANT_URL = "http://localhost:6333"
MODEL_NAME = "BAAI/bge-m3"
MODEL_MAX_TOKENS = 512
SAFE_MAX_TOKENS = 480   # leave headroom for special tokens
TARGET_CHUNK_TOKENS = 320  # includes title/section prefix
OVERLAP_TOKENS = 35        # used when a single paragraph/code block must be split
ENCODE_BATCH_SIZE = 8
UPLOAD_BATCH_SIZE = 48
CHECKPOINT = BASE / ".langchain_docs_index_checkpoint.json"
SKIPPED_LOG = BASE / "langchain_docs_skipped.json"

logger = logging.getLogger("index_docs")


def token_ids(tokenizer, text: str) -> list[int]:
    # verbose=False avoids spurious max-length warnings when measuring large *source* blocks.
    return tokenizer(
        text, add_special_tokens=False, truncation=False, verbose=False
    )["input_ids"]


def token_len(tokenizer, text: str) -> int:
    return len(token_ids(tokenizer, text))


def decode_tokens(tokenizer, ids: list[int]) -> str:
    return tokenizer.decode(
        ids, skip_special_tokens=True, clean_up_tokenization_spaces=False
    ).strip()


def read_frontmatter(raw: str) -> tuple[str, dict]:
    raw = raw.replace("\r\n", "\n").replace("\r", "\n")
    frontmatter = re.match(r"\A---[ \t]*\n(.*?)\n---[ \t]*(?:\n|\Z)", raw, re.S)
    if not frontmatter:
        return raw, {}
    try:
        value = yaml.safe_load(frontmatter.group(1)) or {}
        meta = value if isinstance(value, dict) else {}
    except yaml.YAMLError as exc:
        logger.warning("Invalid YAML frontmatter: %s", exc)
        meta = {}
    return raw[frontmatter.end():], meta


def strip_mdx_scaffolding(raw: str) -> str:
    """Conservative cleaning: preserve code and natural-language content.

    This intentionally does not pretend to fully render dynamic JSX/MDX components.
    Files in src/snippets are indexed separately.
    """
    output = []
    in_fence = False
    fence_char = ""
    fence_length = 0
    in_html_comment = False
    in_mdx_comment = False

    for original in raw.splitlines():
        stripped = original.strip()
        match = re.match(r"^(`{3,}|~{3,})", stripped)
        if match:
            marker = match.group(1)
            if not in_fence:
                in_fence, fence_char, fence_length = True, marker[0], len(marker)
            elif marker[0] == fence_char and len(marker) >= fence_length:
                in_fence = False
            output.append(original)
            continue

        if in_fence:
            output.append(original)
            continue

        # Discard standalone HTML and MDX comment blocks, not code samples.
        if in_html_comment:
            if "-->" in stripped:
                in_html_comment = False
            continue
        if in_mdx_comment:
            if "*/}" in stripped:
                in_mdx_comment = False
            continue
        if stripped.startswith("<!--"):
            if "-->" not in stripped:
                in_html_comment = True
            continue
        if stripped.startswith("{/*"):
            if "*/}" not in stripped:
                in_mdx_comment = True
            continue

        # Import/export statements usually refer to UI components, not documentation prose.
        if re.match(r"^(?:import|export)\s", stripped):
            continue

        # Strip UI markup while retaining text enclosed inside components.
        # Avoid touching lowercase code-like HTML and inline code fragments.
        line = re.sub(r"</?[A-Z][\w.:-]*(?:\s[^<>]*?)?\s*/?>", "", original)
        line = re.sub(r"\{\/\*.*?\*\/\}", "", line)

        # Remove lone closing/opening JSX fragments if possible; preserve prose otherwise.
        if not line.strip():
            continue
        output.append(line)

    return re.sub(r"\n{4,}", "\n\n\n", "\n".join(output)).strip()


def split_sections(markdown: str) -> list[tuple[str, str]]:
    """A heading belongs only to the content after it; heading-like code is ignored."""
    sections: list[tuple[str, str]] = []
    headings: dict[int, str] = {}
    lines: list[str] = []
    in_fence = False
    fence_char = ""
    fence_length = 0

    def flush():
        content = "\n".join(lines).strip()
        if content:
            sections.append((" > ".join(headings[k] for k in sorted(headings)), content))
        lines.clear()

    for line in markdown.splitlines():
        stripped = line.strip()
        fence = re.match(r"^(`{3,}|~{3,})", stripped)
        if fence:
            marker = fence.group(1)
            if not in_fence:
                in_fence, fence_char, fence_length = True, marker[0], len(marker)
            elif marker[0] == fence_char and len(marker) >= fence_length:
                in_fence = False
            lines.append(line)
            continue

        match = re.match(r"^ {0,3}(#{1,6})\s+(.+?)\s*#*\s*$", line)
        if match and not in_fence:
            flush()
            level = len(match.group(1))
            headings = {key: val for key, val in headings.items() if key < level}
            headings[level] = match.group(2).strip()
        else:
            lines.append(line)

    flush()
    return sections


def paragraph_blocks(text: str) -> list[str]:
    """Split at blank lines outside fenced code blocks; keep fences intact."""
    blocks = []
    lines = []
    in_fence = False
    fence_char = ""
    fence_length = 0

    def flush():
        block = "\n".join(lines).strip()
        if block:
            blocks.append(block)
        lines.clear()

    for line in text.splitlines():
        stripped = line.strip()
        fence = re.match(r"^(`{3,}|~{3,})", stripped)
        if fence:
            marker = fence.group(1)
            if not in_fence:
                in_fence, fence_char, fence_length = True, marker[0], len(marker)
            elif marker[0] == fence_char and len(marker) >= fence_length:
                in_fence = False
        if not stripped and not in_fence:
            flush()
        else:
            lines.append(line)
    flush()
    return blocks


def split_oversized_block(block: str, budget: int, tokenizer) -> list[str]:
    """Split extreme paragraphs; when possible keep each code fragment fenced."""
    lines = block.splitlines()
    opener = re.match(r"^\s*(`{3,}|~{3,})(.*)$", lines[0]) if lines else None
    closing = (
        bool(opener) and len(lines) > 1
        and re.match(r"^\s*[`~]{3,}\s*$", lines[-1]) is not None
        and lines[-1].strip()[0] == opener.group(1)[0]
    )
    if closing:
        first, last = lines[0], lines[-1]
        inner = "\n".join(lines[1:-1])
        overhead = token_len(tokenizer, first + "\n" + last) + 3
        inner_budget = budget - overhead
        if inner_budget > 40:
            ids = token_ids(tokenizer, inner)
            step = max(1, inner_budget - min(OVERLAP_TOKENS, inner_budget // 4))
            return [
                first + "\n" + decode_tokens(tokenizer, ids[i:i + inner_budget]) + "\n" + last
                for i in range(0, len(ids), step)
                if ids[i:i + inner_budget]
            ]

    ids = token_ids(tokenizer, block)
    overlap = min(OVERLAP_TOKENS, budget // 4)
    step = max(1, budget - overlap)
    return [
        decode_tokens(tokenizer, ids[i:i + budget])
        for i in range(0, len(ids), step)
        if ids[i:i + budget]
    ]


def chunk_section(title: str, heading: str, body: str, tokenizer) -> list[str]:
    # Long headings are truncated intentionally; full heading is kept in metadata.
    title_prefix = title[:120]
    section_prefix = heading[-220:]
    prefix = f"Document: {title_prefix}\n"
    if section_prefix:
        prefix += f"Section: {section_prefix}\n"
    prefix += "\n"

    prefix_tokens = token_len(tokenizer, prefix)
    budget = min(TARGET_CHUNK_TOKENS - prefix_tokens, SAFE_MAX_TOKENS - prefix_tokens - 4)
    if budget < 48:
        raise ValueError(f"Heading/prefix too long ({prefix_tokens} tokens)")

    pieces = []
    for block in paragraph_blocks(body):
        if token_len(tokenizer, block) <= budget:
            pieces.append(block)
        else:
            pieces.extend(split_oversized_block(block, budget, tokenizer))

    chunks = []
    current = ""
    for piece in pieces:
        candidate = piece if not current else current + "\n\n" + piece
        if token_len(tokenizer, candidate) <= budget:
            current = candidate
        else:
            if current:
                chunks.append(prefix + current)
            current = piece
    if current:
        chunks.append(prefix + current)

    # Ultimate safety check: no chunk should ever silently truncate at embedding time.
    for text in chunks:
        n = token_len(tokenizer, text) + 2
        if n > SAFE_MAX_TOKENS:
            raise ValueError(f"Overlong chunk ({n} tokens): {heading[:80]}")
    return chunks


def repo_revision() -> str:
    try:
        return subprocess.check_output(
            ["git", "-C", str(DOCS_REPO), "rev-parse", "HEAD"],
            text=True, stderr=subprocess.DEVNULL
        ).strip()
    except (OSError, subprocess.CalledProcessError):
        return "main"


def build_chunks(tokenizer) -> tuple[list[dict], list[dict]]:
    paths = sorted(
        p for p in DOCS_ROOT.rglob("*")
        if p.is_file() and p.suffix.lower() in {".md", ".mdx"}
        and not any(x in {"node_modules", ".next", "build"} for x in p.parts)
    )
    print(f"Found {len(paths)} MD/MDX files in {DOCS_ROOT}")
    if not paths:
        raise RuntimeError("No documentation found. Check DOCS_ROOT.")

    rev = repo_revision()
    chunks = []
    skipped = []
    for path in tqdm(paths, desc="Read and chunk"):
        relative = path.relative_to(DOCS_REPO).as_posix()
        try:
            raw = path.read_text(encoding="utf-8-sig")
            text, metadata = read_frontmatter(raw)
            text = strip_mdx_scaffolding(text)
            title = str(metadata.get("title") or path.stem)
            if not text.strip():
                skipped.append({"file": relative, "reason": "empty after cleaning"})
                continue

            source_url = (
                "https://github.com/langchain-ai/docs/blob/"
                + rev + "/" + quote(relative, safe="/")
            )
            part_number = 0
            for section, content in split_sections(text):
                for chunk_text in chunk_section(title, section, content, tokenizer):
                    # Do not index very short isolated labels / navigation fragments.
                    if token_len(tokenizer, chunk_text) < 24:
                        continue
                    point_id = str(uuid.uuid5(
                        uuid.NAMESPACE_URL,
                        f"issuepilot:{relative}:{part_number}"
                    ))
                    chunks.append({
                        "id": point_id,
                        "text": chunk_text,
                        "title": title,
                        "section": section,
                        "source": relative,
                        "source_url": source_url,
                        "product": (
                            relative.split("/")[2]
                            if relative.startswith("src/oss/") and len(relative.split("/")) > 2
                            else (relative.split("/")[1] if "/" in relative else "root")
                        ),
                        "type": "snippet" if relative.startswith("src/snippets/") else "documentation",
                        "version": rev,
                    })
                    part_number += 1
        except Exception as exc:
            # A corrupted file should not silently abort the entire run; report it.
            logger.warning("Skipping %s: %s", relative, exc)
            skipped.append({"file": relative, "reason": f"{type(exc).__name__}: {exc}"})

    SKIPPED_LOG.write_text(json.dumps(skipped, ensure_ascii=False, indent=2), encoding="utf-8")
    if not chunks:
        raise RuntimeError("No chunks built. Check parser and input files.")
    if skipped:
        print(f"WARNING: {len(skipped)} files skipped. Inspect {SKIPPED_LOG.name}")

    counts = Counter(x["source"] for x in chunks)
    print(f"Chunks: {len(chunks)} | files with chunks: {len(counts)}")
    longest = max(token_len(tokenizer, x["text"]) + 2 for x in chunks)
    print(f"Longest embedding text (tokens): {longest} / {MODEL_MAX_TOKENS}")
    assert longest <= SAFE_MAX_TOKENS
    return chunks, skipped


def fingerprint(chunks: list[dict]) -> str:
    h = hashlib.sha256()
    h.update(f"{MODEL_NAME}|{MODEL_MAX_TOKENS}|{TARGET_CHUNK_TOKENS}|{COLLECTION}".encode())
    for item in chunks:
        h.update(item["id"].encode())
        h.update(item["text"].encode("utf-8"))
        h.update(item["source_url"].encode("utf-8"))
    return h.hexdigest()


def save_checkpoint(state: dict) -> None:
    temp = CHECKPOINT.with_suffix(".tmp")
    temp.write_text(json.dumps(state, ensure_ascii=False, indent=2), encoding="utf-8")
    temp.replace(CHECKPOINT)


def current_vector_size(client: QdrantClient) -> int:
    info = client.get_collection(COLLECTION)
    vectors = info.config.params.vectors
    if isinstance(vectors, dict):
        raise RuntimeError("Existing collection uses named vectors, expected unnamed dense vectors")
    return vectors.size


def ensure_collection(client: QdrantClient, reset: bool, size: int) -> None:
    exists = client.collection_exists(COLLECTION)
    if reset and exists:
        print(f"Deleting ONLY collection {COLLECTION!r} (--reset requested)")
        client.delete_collection(COLLECTION)
        exists = False
    if reset and CHECKPOINT.exists():
        CHECKPOINT.unlink()
    if not exists:
        client.create_collection(
            collection_name=COLLECTION,
            vectors_config=models.VectorParams(size=size, distance=models.Distance.COSINE),
        )
    elif current_vector_size(client) != size:
        raise RuntimeError(
            f"Collection {COLLECTION!r} has wrong vector dimension; "
            "use --reset to rebuild it"
        )


def resume_start(client: QdrantClient, chunks: list[dict], digest: str) -> int:
    if not CHECKPOINT.exists():
        return 0
    state = json.loads(CHECKPOINT.read_text(encoding="utf-8"))
    if state.get("fingerprint") != digest or state.get("collection") != COLLECTION:
        if client.count(COLLECTION, exact=True).count:
            raise RuntimeError(
                "Corpus/settings changed since last run; use --reset to remove stale points."
            )
        return 0
    start = int(state.get("next_index", 0))
    if not 0 <= start <= len(chunks):
        return 0
    if start:
        last = chunks[start - 1]["id"]
        if not client.retrieve(COLLECTION, ids=[last], with_payload=False, with_vectors=False):
            print("Checkpoint is stale (last point absent), indexing from the beginning")
            return 0
    return start


def upload_chunks(client: QdrantClient, model: SentenceTransformer, chunks: list[dict], start: int, digest: str) -> None:
    for offset in tqdm(range(start, len(chunks), UPLOAD_BATCH_SIZE), desc="Embedding + upload"):
        batch = chunks[offset:offset + UPLOAD_BATCH_SIZE]
        texts = [x["text"] for x in batch]
        embeddings = model.encode(
            texts,
            batch_size=ENCODE_BATCH_SIZE,
            normalize_embeddings=True,
            convert_to_numpy=True,
            show_progress_bar=False,
        )
        embeddings = np.asarray(embeddings, dtype=np.float32)
        if embeddings.shape != (len(batch), 1024) or not np.isfinite(embeddings).all():
            raise RuntimeError(f"Invalid embedding batch at offset {offset}: {embeddings.shape}")
        points = [
            models.PointStruct(
                id=item["id"],
                vector=vec.tolist(),
                payload={key: val for key, val in item.items() if key != "id"},
            )
            for item, vec in zip(batch, embeddings)
        ]
        for attempt in range(4):
            try:
                client.upload_points(
                    collection_name=COLLECTION,
                    points=points,
                    batch_size=UPLOAD_BATCH_SIZE,
                    parallel=1,             # avoids Windows multiprocessing issues
                    max_retries=3,
                    wait=True,
                )
                break
            except Exception as exc:
                if attempt == 3:
                    raise RuntimeError(f"Upload failed at batch starting {offset}") from exc
                delay = 2 ** (attempt + 1)
                print(f"Temporary Qdrant error: {exc}; retry in {delay}s")
                time.sleep(delay)

        save_checkpoint({
            "fingerprint": digest,
            "collection": COLLECTION,
            "next_index": offset + len(batch),
        })


def smoke_test(client: QdrantClient, model: SentenceTransformer) -> None:
    query = "How to persist LangChain agent conversation history using a checkpointer?"
    vector = model.encode(query, normalize_embeddings=True).tolist()
    result = client.query_points(
        collection_name=COLLECTION,
        query=vector,
        limit=5,
        with_payload=True,
    )
    print("\nRetrieval sanity check:")
    for rank, point in enumerate(result.points, 1):
        payload = point.payload or {}
        print(f"  {rank}. {point.score:.3f} | {payload.get('source')} | {payload.get('section')}")
    if not result.points:
        raise RuntimeError("Qdrant search returned no results after indexing")


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--reset", action="store_true", help="Recreate ONLY 'documentation' collection")
    parser.add_argument("--dry-run", action="store_true", help="Build and inspect chunks without uploading")
    args = parser.parse_args()
    if not DOCS_ROOT.is_dir():
        raise FileNotFoundError(f"Missing documentation directory: {DOCS_ROOT}")

    print("CUDA:", torch.cuda.is_available())
    model = SentenceTransformer(MODEL_NAME, device="cuda:0" if torch.cuda.is_available() else "cpu")
    model.max_seq_length = MODEL_MAX_TOKENS
    chunks, skipped = build_chunks(model.tokenizer)
    print("\nSample chunk:\n", chunks[0]["text"][:1200])
    if args.dry_run:
        print("Dry run complete: nothing uploaded")
        return

    client = QdrantClient(url=QDRANT_URL, timeout=120)
    try:
        client.get_collections()
        print("Connected to Qdrant at", QDRANT_URL)
    except Exception as exc:
        raise ConnectionError(f"Qdrant is unreachable at {QDRANT_URL}. Start Docker container first") from exc
    dimension = model.get_sentence_embedding_dimension()
    if dimension != 1024:
        raise RuntimeError(f"Expected 1024-dimensional BGE-M3, got {dimension}")

    ensure_collection(client, args.reset, dimension)
    digest = fingerprint(chunks)
    start = resume_start(client, chunks, digest)
    print(f"Resuming at chunk {start} / {len(chunks)}")
    upload_chunks(client, model, chunks, start, digest)

    count = client.count(COLLECTION, exact=True).count
    print(f"\nQdrant points: {count} | expected chunks: {len(chunks)}")
    if count != len(chunks):
        raise RuntimeError(
            "Count mismatch (stale points or incomplete upload). "
            "If this collection was previously indexed, run again with --reset."
        )
    smoke_test(client, model)
    print("\nDone. Retrieval searches do NOT need to rerun this script.")


if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO, format="%(levelname)s: %(message)s")
    main()
