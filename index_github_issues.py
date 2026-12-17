"""Index a public GitHub repository's closed Issues for hybrid retrieval."""

import argparse
import hashlib
import json
import os
from pathlib import Path
from tempfile import gettempdir
import uuid

import requests
from dotenv import load_dotenv

from github_issues import closing_pr, issue_pages, repository_name
from issue_text import extract_body
from issue_solutions import RESOLVED, SOLUTIONS, available_timestamp, solution_id, solution_sections
from hybrid_search_docs_v2 import DENSE_MODEL, QDRANT_URL, SPARSE_MODEL, SPARSE_NAME


COLLECTIONS = {"resolved": RESOLVED, "unconfirmed": "github_issues_unconfirmed"}


def stored_points(client, collection, repository, dimension):
    from qdrant_client import models
    from qdrant_client.http.exceptions import UnexpectedResponse

    if not client.collection_exists(collection):
        try:
            client.create_collection(
                collection, vectors_config=models.VectorParams(size=dimension, distance=models.Distance.COSINE),
                sparse_vectors_config={SPARSE_NAME: models.SparseVectorParams(modifier=models.Modifier.IDF)},
            )
        except UnexpectedResponse as error:
            if error.status_code != 409 or not client.collection_exists(collection):
                raise
    condition = models.FieldCondition(key="repository_key", match=models.MatchValue(value=repository.lower()))
    fingerprints = {}
    offset = None
    while True:
        rows, offset = client.scroll(collection, scroll_filter=models.Filter(must=[condition]),
                                     offset=offset, limit=256, with_vectors=False, with_payload=["fingerprint"])
        fingerprints.update((str(row.id), row.payload.get("fingerprint")) for row in rows)
        if offset is None:
            return fingerprints


def issue_chunks(session, repository, issue, tokenizer, include_solutions=False):
    from index_langchain_docs_v2 import chunk_section

    pr = closing_pr(session, issue)
    status = "resolved" if pr else "unconfirmed"
    metadata = dict(repository=repository, repository_key=repository.lower(), issue_number=issue["number"],
                    title=issue["title"], url=issue["url"], linked_pr=pr, created_at=issue["createdAt"],
                    resolution_status=status, source_url=issue["url"], source=f"{repository}#{issue['number']}",
                    available_ts=available_timestamp(issue.get("updatedAt"), issue.get("closedAt")))
    problem, trace = extract_body(issue["body"])
    sections = [("Description", problem), ("Traceback", trace)]
    if not (problem or trace):
        sections = [("Title", issue["title"])]
    for section, body in sections:
        for index, text in enumerate(chunk_section(issue["title"], section, body, tokenizer)):
            point_id = str(uuid.uuid5(uuid.NAMESPACE_URL, f"github:{issue['id']}:{section}:{index}"))
            payload = dict(metadata, text=text, section=section, chunk_index=index)
            payload["fingerprint"] = hashlib.sha256(json.dumps(payload, sort_keys=True).encode()).hexdigest()
            yield COLLECTIONS[status], point_id, payload
    if pr and include_solutions:
        for meta, section, kind, url, body in solution_sections(session, issue, pr):
            for index, text in enumerate(chunk_section(issue["title"], section, body, tokenizer)):
                point_id = solution_id(issue["url"], pr, section, index)
                payload = dict(meta, repository=repository, repository_key=repository.lower(),
                               section=section, evidence_type=kind, source_url=url, text=text,
                               resolution_status=status, chunk_index=index)
                payload["fingerprint"] = hashlib.sha256(json.dumps(payload, sort_keys=True).encode()).hexdigest()
                yield SOLUTIONS, point_id, payload


def upload(client, collection, batch, dense, bm25):
    from qdrant_client import models
    from index_langchain_docs_v2 import ENCODE_BATCH_SIZE

    texts = [payload["text"] for _, payload in batch]
    vectors = dense.encode(texts, normalize_embeddings=True, batch_size=ENCODE_BATCH_SIZE)
    points = []
    for (point_id, payload), vector, lexical in zip(batch, vectors, bm25.embed(texts), strict=True):
        sparse = models.SparseVector(indices=lexical.indices.tolist(), values=lexical.values.tolist())
        points.append(models.PointStruct(id=point_id, payload=payload,
                                         vector={"": vector.tolist(), SPARSE_NAME: sparse}))
    client.upsert(collection, points, wait=True)


def sync(session, repository, client, dense, bm25, *, include_solutions=True, destinations=None, on_issue=None):
    from index_langchain_docs_v2 import UPLOAD_BATCH_SIZE

    existing = None
    destinations = destinations or {}
    counts = dict.fromkeys(COLLECTIONS, 0)
    for canonical, issues in issue_pages(session, repository):
        if existing is None:
            names = list(COLLECTIONS.values())
            if include_solutions:
                names.append(SOLUTIONS)
            existing = {destinations.get(name, name): stored_points(client, destinations.get(name, name), canonical, dense.get_sentence_embedding_dimension())
                        for name in names}
        batches = {name: [] for name in existing}
        for issue in issues:
            status = None
            linked_pr = None
            for name, point_id, payload in issue_chunks(session, canonical, issue, dense.tokenizer, include_solutions):
                name = destinations.get(name, name)
                linked_pr = payload.get("linked_pr") or linked_pr
                status = payload["resolution_status"]
                if existing[name].pop(point_id, None) == payload["fingerprint"]:
                    continue
                batch = batches[name]
                batch.append((point_id, payload))
                if len(batch) >= UPLOAD_BATCH_SIZE:
                    upload(client, name, batch, dense, bm25)
                    batch.clear()
            if status:
                counts[status] += 1
                if on_issue:
                    on_issue(issue, status, linked_pr)
        for name, batch in batches.items():
            if batch:
                upload(client, name, batch, dense, bm25)
    # Only a successfully exhausted repository snapshot can identify stale chunks.
    for name, stale in existing.items():
        ids = list(stale)
        for start in range(0, len(ids), 128):
            client.delete(name, ids[start:start + 128], wait=True)
    return counts


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("repository_url", type=repository_name, metavar="https://github.com/OWNER/REPO")
    parser.add_argument("--qdrant-url", default=QDRANT_URL)
    args = parser.parse_args()
    load_dotenv()
    token = os.environ.get("GITHUB_TOKEN")
    if not token:
        parser.error("Set GITHUB_TOKEN in the environment or .env for the GitHub GraphQL API")

    from fastembed import SparseTextEmbedding
    from filelock import FileLock
    from qdrant_client import QdrantClient
    from sentence_transformers import SentenceTransformer
    from index_langchain_docs_v2 import MODEL_MAX_TOKENS

    dense = SentenceTransformer(DENSE_MODEL)
    dense.max_seq_length = MODEL_MAX_TOKENS
    bm25 = SparseTextEmbedding(model_name=SPARSE_MODEL, language="english")
    client = QdrantClient(url=args.qdrant_url, timeout=120)
    try:
        with requests.Session() as session:
            session.headers.update({"Authorization": f"Bearer {token}", "User-Agent": "IssuePilot"})
            # Two local importers must not reconcile competing snapshots of the same repo.
            repo_key = hashlib.sha256(args.repository_url.lower().encode()).hexdigest()
            with FileLock(Path(gettempdir()) / f"issuepilot-{repo_key}.lock"):
                counts = sync(session, args.repository_url, client, dense, bm25)
            print(f"{args.repository_url}: resolved={counts['resolved']}, unconfirmed={counts['unconfirmed']}")
    finally:
        client.close()


if __name__ == "__main__":
    main()
