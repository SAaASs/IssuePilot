"""Evaluate synthetic retrieval questions using the EXISTING hybrid_search_docs_v2.py.

Example:
  python evaluate_synthetic_retrieval.py --out synthetic_eval

Evaluates 6 approaches: Dense, BM25, Hybrid, Dense+rerank,
Hybrid+rerank, Hybrid+rerank+soft product/language preferences.

IMPORTANT:
  The generator supplies ONE known-answer SOURCE and SEED CHUNK per query.
  Thus source_hit@30 = 'retrieved originating page in 30 chunks', NOT exhaustive
  Recall@30 over every relevant page. Other pages can answer correctly.
  The seed source is weak, model-generated ground truth.
"""
from __future__ import annotations

import argparse
import json
from collections import defaultdict
from pathlib import Path
from statistics import mean

from hybrid_search_docs_v2 import (
    HybridDocumentSearcher,
    apply_preferences,
    infer_query_preferences,
)

SYSTEMS = {
    "dense": "Dense",
    "bm25": "BM25",
    "hybrid": "Hybrid RRF",
    "dense_rerank": "Dense + reranker",
    "hybrid_rerank": "Hybrid + reranker",
    "hybrid_prefs": "Hybrid + reranker + preferences",
}


def read_jsonl(path: Path):
    items = []
    if not path.exists():
        return items
    with path.open(encoding="utf-8") as handle:
        for line in handle:
            if line.strip():
                items.append(json.loads(line))
    return items


def append_jsonl(path: Path, item: dict) -> None:
    with path.open("a", encoding="utf-8") as handle:
        handle.write(json.dumps(item, ensure_ascii=False) + "\n")
        handle.flush()


def rankings_from_points(points):
    return [
        {"id": str(point.id), "source": str((point.payload or {}).get("source", ""))}
        for point in points
    ]


def rankings_from_rows(rows):
    return [{"id": str(row["id"]), "source": str(row.get("source", ""))} for row in rows]


def reciprocal_rank(rows: list[dict], field: str, target: str, k: int) -> float:
    for rank, row in enumerate(rows[:k], 1):
        if row.get(field) == target:
            return 1.0 / rank
    return 0.0


def hit(rows: list[dict], field: str, target: str, k: int) -> float:
    return float(any(row.get(field) == target for row in rows[:k]))


def compute_metrics(evaluations: list[dict], k_recall: int, k_mrr: int):
    accum = defaultdict(lambda: defaultdict(list))
    for evaluation in evaluations:
        for system_name, rows in evaluation["rankings"].items():
            metrics = {
                "seed_page_hit": hit(rows, "source", evaluation["source"], k_recall),
                "seed_page_mrr": reciprocal_rank(rows, "source", evaluation["source"], k_mrr),
                "seed_chunk_hit": hit(rows, "id", evaluation["point_id"], k_recall),
            }
            for metric, value in metrics.items():
                accum[system_name][metric].append(value)
    return {
        system: {key: round(mean(values), 4) for key, values in metrics.items()}
        for system, metrics in accum.items()
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, default=Path("synthetic_eval"))
    parser.add_argument("--candidate-k", type=int, default=30)
    parser.add_argument("--mrr-k", type=int, default=10)
    parser.add_argument("--max-queries", type=int, default=0, help="0 = all")
    parser.add_argument("--fresh", action="store_true", help="Clear previous evaluation checkpoint")
    args = parser.parse_args()

    folder = args.out.resolve()
    dataset_path = folder / "dataset.jsonl"
    if not dataset_path.exists():
        raise FileNotFoundError(
            f"Missing {dataset_path}. Run generate_synthetic_retrieval.py first."
        )
    examples = read_jsonl(dataset_path)
    if args.max_queries:
        examples = examples[:args.max_queries]
    if not examples:
        raise RuntimeError("No synthetic test questions")

    checkpoint = folder / "evaluation_runs.jsonl"
    settings_file = folder / "evaluation_settings.json"
    settings = {"candidate_k": args.candidate_k, "mrr_k": args.mrr_k}
    if args.fresh:
        checkpoint.unlink(missing_ok=True)
        settings_file.unlink(missing_ok=True)
    if settings_file.exists():
        previous_settings = json.loads(settings_file.read_text(encoding="utf-8"))
        if previous_settings != settings:
            raise RuntimeError("Evaluation settings changed; use --fresh to recalculate")
    else:
        settings_file.write_text(json.dumps(settings, indent=2), encoding="utf-8")
    old = read_jsonl(checkpoint)
    cached = {row["id"]: row for row in old}
    pending = [example for example in examples
               if example["id"] not in cached
               or cached[example["id"]].get("query") != example["query"]
               or cached[example["id"]].get("source") != example["source"]
               or cached[example["id"]].get("point_id") != example["point_id"]]
    if pending:
        searcher = HybridDocumentSearcher()
        for n, example in enumerate(pending, 1):
            question = example["query"]
            vectors = searcher.vectors(question)
            dense = searcher.retrieve(question, "dense", args.candidate_k, vectors)
            sparse = searcher.retrieve(question, "sparse", args.candidate_k, vectors)
            hybrid = searcher.retrieve(question, "hybrid", args.candidate_k, vectors)

            dense_reranked = searcher.rerank(question, dense)
            hybrid_reranked = searcher.rerank(question, hybrid)
            product, language = infer_query_preferences(question, "auto", "auto")
            preferred = apply_preferences(hybrid_reranked, product, language)

            row = {
                "id": example["id"],
                "query": question,
                "source": example["source"],
                "point_id": example["point_id"],
                "rankings": {
                    "dense": rankings_from_points(dense),
                    "bm25": rankings_from_points(sparse),
                    "hybrid": rankings_from_points(hybrid),
                    "dense_rerank": rankings_from_rows(dense_reranked),
                    "hybrid_rerank": rankings_from_rows(hybrid_reranked),
                    "hybrid_prefs": rankings_from_rows(preferred),
                },
            }
            append_jsonl(checkpoint, row)
            cached[row["id"]] = row
            print(f"[{n}/{len(pending)}] {question}")

    evals = [cached[item["id"]] for item in examples]
    scores = compute_metrics(evals, args.candidate_k, args.mrr_k)

    print(f"\nEvaluated {len(evals)} synthetic questions (one known source per question)")
    print(f"{'System':<36} {'SourceHit@'+str(args.candidate_k):>13} {'SourceMRR@'+str(args.mrr_k):>14} {'ChunkHit@'+str(args.candidate_k):>13}")
    print("-" * 81)
    for key, name in SYSTEMS.items():
        row = scores[key]
        print(f"{name:<36} {row['seed_page_hit']:>13.4f} "
              f"{row['seed_page_mrr']:>14.4f} {row['seed_chunk_hit']:>13.4f}")

    summary = {
        "evaluated": len(evals),
        "candidate_k": args.candidate_k,
        "mrr_k": args.mrr_k,
        "metrics": scores,
        "warning": (
            "Only the originating page/chunk is known. This is a synthetic "
            "source recovery proxy, NOT exhaustive Recall@30 and NOT a human-gold test."
        ),
    }
    (folder / "evaluation_metrics.json").write_text(
        json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8"
    )
    print(f"\nSaved: {folder / 'evaluation_metrics.json'}")


if __name__ == "__main__":
    main()
