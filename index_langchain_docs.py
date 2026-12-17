"""Index local LangChain MD/MDX docs into Qdrant using BGE-M3.

Run from the folder containing langchain-docs/:
    python index_langchain_docs.py
    python index_langchain_docs.py --reset   # deletes ONLY the documentation collection

On interruption, run again without --reset to resume from the checkpoint.
Requires mdx_parser.py in the same folder. After --reset, run BM25 backfill.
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
from datetime import datetime
from pathlib import Path
from urllib.parse import quote

import numpy as np
import torch
import yaml
from qdrant_client import QdrantClient, models
from sentence_transformers import SentenceTransformer
from tqdm.auto import tqdm
from mdx_parser import MdxParser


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
MDX_REPORT = BASE / "langchain_docs_mdx_parse_report.json"
INDEX_SNIPPETS_SEPARATELY = False  # Inline imported code into original pages; avoid duplicate code-only hits.
PARSER_VERSION = "mdx_v2_language_branches_inlined_snippets"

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
    """Split large fenced examples at LINE boundaries, keeping valid fences.

    Only an individual overlong source line falls back to token splitting.
    The original v1 implementation split long code directly at arbitrary token
    boundaries, corrupting Python indentation and sometimes identifiers.
    """
    lines = block.splitlines()
    opener = re.match(r"^\s*(`{3,}|~{3,})(.*)$", lines[0]) if lines else None
    closing = (
        bool(opener) and len(lines) > 1
        and re.match(r"^\s*[`~]{3,}\s*$", lines[-1]) is not None
        and lines[-1].strip()[0] == opener.group(1)[0]
    )
    if closing:
        first, last = lines[0], lines[-1]
        overhead = token_len(tokenizer, first + "\n" + last) + 4
        inner_budget = budget - overhead
        if inner_budget > 40:
            inner_lines = lines[1:-1]
            result = []
            current: list[str] = []

            def emit():
                if current:
                    result.append(first + "\n" + "\n".join(current) + "\n" + last)

            for line in inner_lines:
                if token_len(tokenizer, line) > inner_budget:
                    # Extreme single lines cannot be split without breaking code;
                    # preserve as much as possible and keep the surrounding fence.
                    if current:
                        emit()
                        current = []
                    ids = token_ids(tokenizer, line)
                    for pos in range(0, len(ids), inner_budget):
                        result.append(first + "\n" + decode_tokens(tokenizer, ids[pos:pos + inner_budget]) + "\n" + last)
                    continue

                tentative = current + [line]
                if current and token_len(tokenizer, "\n".join(tentative)) > inner_budget:
                    emit()
                    # A small line-level overlap preserves local context without
                    # cutting through Python, shell or JS syntax.
                    overlap = current[-2:]
                    current = overlap + [line]
                    while overlap and token_len(tokenizer, "\n".join(current)) > inner_budget:
                        overlap = overlap[1:]
                        current = overlap + [line]
                else:
                    current = tentative
            emit()
            return result

    # Ordinary prose paragraphs: token overlap is safe here.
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


def source_product(relative: str) -> str:
    parts = relative.split("/")
    if relative.startswith("src/langsmith/"):
        return "langsmith"
    if relative.startswith("src/oss/langchain/"):
        return "langchain"
    if relative.startswith("src/oss/langgraph/"):
        return "langgraph"
    if relative.startswith("src/oss/deepagents/"):
        return "deepagents"
    if relative.startswith("src/oss/python/") or relative.startswith("src/oss/javascript/"):
        return "langchain"
    return "other"


def build_chunks(tokenizer, snapshot_published_at=None) -> tuple[list[dict], list[dict]]:
    paths = sorted(
        p for p in DOCS_ROOT.rglob("*")
        if p.is_file() and p.suffix.lower() in {".md", ".mdx"}
        and not any(x in {"node_modules", ".next", "build"} for x in p.parts)
        and (INDEX_SNIPPETS_SEPARATELY or not p.relative_to(DOCS_ROOT).parts[0] == "snippets")
    )
    print(f"Found {len(paths)} primary MD/MDX files in {DOCS_ROOT}")
    if not paths:
        raise RuntimeError("No documentation found. Check DOCS_ROOT.")

    rev = repo_revision()
    available_ts = None
    if rev != "main":
        git = ["git", "-C", str(DOCS_REPO)]
        if not subprocess.check_output(git + ["status", "--porcelain", "--untracked-files=all"]).strip():
            # A commit timestamp alone is not evidence that the revision was public.
            available_ts = int(time.time())
            if snapshot_published_at is not None:
                date = datetime.fromisoformat(snapshot_published_at)
                committed = int(subprocess.check_output(git + ["show", "-s", "--format=%ct", rev]))
                if date.tzinfo is None or not committed <= date.timestamp() <= time.time():
                    raise ValueError("Expected a verified publication time with timezone, between commit time and now")
                available_ts = date.timestamp()
    if snapshot_published_at is not None and available_ts is None:
        raise ValueError("Dating a historical revision requires a clean Git checkout")
    chunks = []
    skipped = []
    parse_warnings = []
    parser = MdxParser(DOCS_REPO)
    total_embeds = 0
    for path in tqdm(paths, desc="Read/expand MDX and chunk"):
        relative = path.relative_to(DOCS_REPO).as_posix()
        try:
            raw = path.read_text(encoding="utf-8-sig")
            _, metadata = read_frontmatter(raw)
            title = str(metadata.get("title") or path.stem)
            sections = parser.parse(relative)
            if parser.stats.unresolved_snippets:
                parse_warnings.append({"file": relative, "missing_snippets": sorted(parser.stats.unresolved_snippets)})
            total_embeds += len(parser.stats.inlined_snippets)
            if not sections:
                skipped.append({"file": relative, "reason": "no usable content after expanding MDX"})
                continue

            source_url = (
                "https://github.com/langchain-ai/docs/blob/"
                + rev + "/" + quote(relative, safe="/")
            )
            # Assign IDs independently for each language, so rebuilding produces
            # stable IDs and avoids mixing Python and JavaScript examples.
            part_counter: dict[str, int] = {}
            for parsed in sections:
                for chunk_text in chunk_section(title, parsed.heading, parsed.text, tokenizer):
                    if token_len(tokenizer, chunk_text) < 24:
                        continue
                    language = parsed.language
                    number = part_counter.get(language, 0)
                    part_counter[language] = number + 1
                    point_id = str(uuid.uuid5(
                        uuid.NAMESPACE_URL,
                        f"issuepilot:{PARSER_VERSION}:{relative}:{language}:{number}"
                    ))
                    chunks.append({
                        "id": point_id,
                        "text": chunk_text,
                        "title": title,
                        "section": parsed.heading,
                        "source": relative,
                        "source_url": source_url,
                        "product": source_product(relative),
                        "language": language,
                        "type": "snippet" if relative.startswith("src/snippets/") else "documentation",
                        "version": rev,
                        "available_ts": available_ts,
                        "parser_version": PARSER_VERSION,
                    })
        except Exception as exc:
            logger.warning("Skipping %s: %s", relative, exc)
            skipped.append({"file": relative, "reason": f"{type(exc).__name__}: {exc}"})

    SKIPPED_LOG.write_text(json.dumps(skipped, ensure_ascii=False, indent=2), encoding="utf-8")
    MDX_REPORT.write_text(json.dumps({
        "parser_version": PARSER_VERSION,
        "expanded_snippets_count": total_embeds,
        "unresolved": parse_warnings,
        "skipped": skipped,
    }, ensure_ascii=False, indent=2), encoding="utf-8")
    if not chunks:
        raise RuntimeError("No chunks built. Check parser and input files.")
    if skipped or parse_warnings:
        print(f"WARNING: skipped pages={len(skipped)}, unresolved snippets on pages={len(parse_warnings)}")
        print("Inspect", MDX_REPORT.name)

    counts = Counter(x["source"] for x in chunks)
    langs = Counter(x["language"] for x in chunks)
    print(f"Chunks: {len(chunks)} | files with chunks: {len(counts)} | languages: {dict(langs)}")
    longest = max(token_len(tokenizer, x["text"]) + 2 for x in chunks)
    print(f"Longest embedding text (tokens): {longest} / {MODEL_MAX_TOKENS}")
    assert longest <= SAFE_MAX_TOKENS
    return chunks, skipped


def fingerprint(chunks: list[dict]) -> str:
    h = hashlib.sha256()
    h.update(f"{PARSER_VERSION}|{MODEL_NAME}|{MODEL_MAX_TOKENS}|{TARGET_CHUNK_TOKENS}|{COLLECTION}".encode())
    for item in chunks:
        h.update(item["id"].encode())
        h.update(item["text"].encode("utf-8"))
        h.update(item["language"].encode("utf-8"))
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
    parser.add_argument("--date-existing", action="store_true",
                        help="Set historical timestamps on matching existing chunks from a clean Git snapshot")
    parser.add_argument("--snapshot-published-at", help="Verified public availability of the checked-out revision (ISO 8601)")
    parser.add_argument("--reset", action="store_true", help="Delete and rebuild ONLY the 'documentation' collection. Requires BM25 backfill after.")
    parser.add_argument("--dry-run", action="store_true", help="Build and inspect chunks without uploading")
    args = parser.parse_args()
    if not DOCS_ROOT.is_dir():
        raise FileNotFoundError(f"Missing documentation directory: {DOCS_ROOT}")

    if args.date_existing:
        if args.reset or args.dry_run:
            parser.error("--date-existing is a separate metadata-only operation")
        if not args.snapshot_published_at:
            parser.error("--date-existing requires --snapshot-published-at")
        from transformers import AutoTokenizer
        chunks, _ = build_chunks(AutoTokenizer.from_pretrained(MODEL_NAME), args.snapshot_published_at)
        client = QdrantClient(url=QDRANT_URL, timeout=120)
        updated = 0
        try:
            for offset in range(0, len(chunks), UPLOAD_BATCH_SIZE):
                by_id = {c["id"]: c for c in chunks[offset:offset + UPLOAD_BATCH_SIZE]}
                rows = client.retrieve(COLLECTION, ids=list(by_id), with_payload=True, with_vectors=False)
                matched = [r.id for r in rows if all(r.payload.get(k) == by_id[str(r.id)][k]
                           for k in ("version", "text", "source_url", "title", "section", "source"))]
                if matched:
                    client.set_payload(COLLECTION, {"available_ts": chunks[0]["available_ts"]}, matched, wait=True)
                    updated += len(matched)
        finally:
            client.close()
        print(f"Dated {updated} verified existing documentation chunks")
        return
    print("CUDA:", torch.cuda.is_available())
    model = SentenceTransformer(MODEL_NAME, device="cuda:0" if torch.cuda.is_available() else "cpu")
    model.max_seq_length = MODEL_MAX_TOKENS
    chunks, skipped = build_chunks(model.tokenizer, args.snapshot_published_at)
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

    if args.reset:
        print("IMPORTANT: --reset will remove dense AND sparse BM25 vectors from documentation.")
        print("After indexing, run: python add_bm25_to_qdrant.py --rebuild")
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
    print("\nDone. Run python add_bm25_to_qdrant.py --rebuild to restore BM25 after --reset.")
    print("Retrieval searches do NOT need to rerun this script.")


if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO, format="%(levelname)s: %(message)s")
    main()
