"""Backfill sparse BM25 vectors for existing Qdrant 'documentation' points.

Run once after dense indexing:
  python add_bm25_to_qdrant.py

Resume after an interruption by running the same command again.
After reindexing/changing source documentation, use --rebuild to refresh BM25.

IMPORTANT: Does not delete collections, overwrite dense vectors, or recompute BGE-M3.
Requires Qdrant server >= 1.18 (tested API against Qdrant 1.20 docs).
"""
from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

from fastembed import SparseTextEmbedding
from qdrant_client import QdrantClient, models
from tqdm.auto import tqdm

QDRANT_URL = "http://localhost:6333"
COLLECTION = "documentation"
SPARSE_NAME = "bm25"
BM25_MODEL = "Qdrant/bm25"
BATCH_SIZE = 64
STATE_FILE = Path(__file__).with_name(".bm25_backfill_checkpoint.json")


def save_state(state: dict) -> None:
    temp = STATE_FILE.with_suffix(".tmp")
    temp.write_text(json.dumps(state, indent=2), encoding="utf-8")
    temp.replace(STATE_FILE)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--rebuild", action="store_true", help="Recompute sparse BM25 for every current point")
    args = parser.parse_args()

    client = QdrantClient(url=QDRANT_URL, timeout=120)
    if not client.collection_exists(COLLECTION):
        raise RuntimeError(f"Qdrant collection {COLLECTION!r} not found. Index dense docs first.")

    info = client.get_collection(COLLECTION)
    dense_config = info.config.params.vectors
    if isinstance(dense_config, dict):
        raise RuntimeError("Expected existing unnamed dense vector, not named dense vectors.")

    # Add BM25 sparse vector field to the existing collection, preserving dense data.
    sparse_config = info.config.params.sparse_vectors or {}
    created_sparse = SPARSE_NAME not in sparse_config
    if created_sparse:
        client.create_vector_name(
            collection_name=COLLECTION,
            vector_name=SPARSE_NAME,
            vector_name_config=models.SparseVectorNameConfig(
                sparse=models.SparseVectorConfig(modifier=models.Modifier.IDF)
            ),
        )
        print("Added sparse vector field:", SPARSE_NAME)
    elif sparse_config[SPARSE_NAME].modifier != models.Modifier.IDF:
        raise RuntimeError("Existing 'bm25' sparse vector does not have modifier=IDF")

    num_points = client.count(collection_name=COLLECTION, exact=True).count
    if not num_points:
        raise RuntimeError("Collection contains zero points.")
    print("Existing dense points:", num_points)

    state = {}
    if STATE_FILE.exists() and not args.rebuild and not created_sparse:
        state = json.loads(STATE_FILE.read_text(encoding="utf-8"))
        if state.get("collection") != COLLECTION or state.get("count") != num_points:
            print("Collection count changed: restarting BM25 backfill from the beginning")
            state = {}
    if args.rebuild:
        state = {}

    if state.get("finished"):
        # A collection can have been re-created with the same number of points.
        # Do not blindly trust an old checkpoint if BM25 data is absent.
        check, _ = client.scroll(collection_name=COLLECTION, limit=1,
                                 with_payload=False, with_vectors=[SPARSE_NAME])
        has_sparse = bool(check and isinstance(check[0].vector, dict)
                          and SPARSE_NAME in check[0].vector)
        if has_sparse:
            print("Previous BM25 backfill is marked complete. Use --rebuild after changing the corpus.")
            return
        print("Checkpoint says finished, but sparse data is missing. Starting again.")
        state = {}

    offset = state.get("offset")
    done = int(state.get("done", 0)) if state else 0
    model = SparseTextEmbedding(model_name=BM25_MODEL, language="english")
    print("Resume from offset:", offset, "| previously processed:", done)

    with tqdm(total=num_points, initial=min(done, num_points), desc="BM25 backfill", unit="point") as progress:
        while True:
            points, next_offset = client.scroll(
                collection_name=COLLECTION,
                offset=offset,
                limit=BATCH_SIZE,
                with_payload=["text"],
                with_vectors=False,
            )
            if not points:
                break
            valid = [p for p in points if isinstance((p.payload or {}).get("text"), str)
                     and (p.payload or {}).get("text", "").strip()]
            missing_text = len(points) - len(valid)
            if missing_text:
                print(f"WARNING: skipping {missing_text} points with missing text field")

            if valid:
                texts = [p.payload["text"] for p in valid]
                sparse_vectors = list(model.embed(texts, parallel=None))
                updates = []
                for p, emb in zip(valid, sparse_vectors):
                    indices = emb.indices.tolist()
                    if not indices:
                        continue
                    updates.append(
                        models.PointVectors(
                            id=p.id,
                            vector={
                                SPARSE_NAME: models.SparseVector(
                                    indices=indices,
                                    values=emb.values.tolist(),
                                )
                            },
                        )
                    )
                if updates:
                    for attempt in range(5):
                        try:
                            client.update_vectors(
                                collection_name=COLLECTION,
                                points=updates,
                                wait=True,
                            )
                            break
                        except Exception as exc:
                            if attempt == 4:
                                raise RuntimeError("BM25 vector update failed; restart to resume") from exc
                            wait_s = 2 ** attempt
                            print(f"Qdrant request failed ({exc}); retry in {wait_s}s")
                            time.sleep(wait_s)

            done += len(points)
            offset = next_offset
            save_state({"collection": COLLECTION, "count": num_points,
                        "offset": offset, "done": done, "finished": next_offset is None})
            progress.update(len(points))
            if next_offset is None:
                break

    print("Done: sparse BM25 backfill. Dense vectors were not modified.")
    # Check at least one of the points has BM25 sparse data.
    sample, _ = client.scroll(collection_name=COLLECTION, limit=1,
                              with_payload=False, with_vectors=[SPARSE_NAME])
    if sample and not (isinstance(sample[0].vector, dict) and SPARSE_NAME in sample[0].vector):
        print("WARNING: first point does not have BM25. Check skipped/empty texts.")


if __name__ == "__main__":
    main()
