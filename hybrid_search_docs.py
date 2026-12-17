"""IssuePilot documentation search: BGE-M3 + BM25 + Qdrant RRF + BGE reranker.

Optional *soft* preference for LangChain/LangGraph/LangSmith and Python/JS.
No indexing, upserts or collection changes are performed by this script.

Examples:
    python hybrid_search_docs.py "How do I add custom tools to LangChain in Python?"
    python hybrid_search_docs.py "How do I configure Ollama?" --product langchain --language python
    python hybrid_search_docs.py "How do I configure Ollama?" --product any --language any
"""
from __future__ import annotations

import argparse
import math
import re
from typing import Any

import numpy as np
from issue_solutions import RESOLVED, SOLUTIONS, solution_id

QDRANT_URL = "http://localhost:6333"
COLLECTION = "documentation"
SPARSE_NAME = "bm25"
DENSE_MODEL = "BAAI/bge-m3"
SPARSE_MODEL = "Qdrant/bm25"
RERANK_MODEL = "BAAI/bge-reranker-v2-m3"
BRANCH_LIMIT = 60
CANDIDATE_LIMIT = 30
PREFERENCE_STRENGTH = 1.0


def infer_query_preferences(query: str, product: str = "auto", language: str = "auto") -> tuple[str | None, str | None]:
    """Explicit preferences take precedence; auto uses query terms, default Python for code queries."""
    q = query.lower()
    if product == "auto":
        matches = [name for name, pat in (
            ("langgraph", r"\blanggraph\b"),
            ("langsmith", r"\blangsmith\b"),
            ("langchain", r"\blangchain\b"),
        ) if re.search(pat, q)]
        # Explicit cross-product comparisons should not be narrowed by a guessed product.
        product = matches[0] if len(matches) == 1 else "any"
    if language == "auto":
        if re.search(r"\b(typescript|javascript|node\.?js|js|ts)\b", q):
            language = "javascript"
        elif re.search(r"\bpython\b|\bpydantic\b|\bpip\b", q):
            language = "python"
        else:
            # This IssuePilot prototype primarily serves Python issues.
            language = "python"
    return (None if product == "any" else product,
            None if language == "any" else language)


def source_product(source: str) -> str | None:
    """Read source path, rather than the old `product` payload, which encodes python/javascript as products."""
    s = source.lower().replace("\\", "/")
    if s.startswith("src/langsmith/"):
        return "langsmith"
    for p in ("langchain", "langgraph", "deepagents"):
        if s.startswith(f"src/oss/{p}/"):
            return p
    if s.startswith("src/oss/python/") or s.startswith("src/oss/javascript/") or s.startswith("src/oss/integrations/"):
        return "langchain"  # Most integration pages describe LangChain interfaces.
    return None


def source_language(source: str, text: str = "") -> str | None:
    s = source.lower().replace("\\", "/")
    if s.startswith("src/oss/python/"):
        return "python"
    if s.startswith("src/oss/javascript/"):
        return "javascript"
    # Generic product docs often mix Python and JS in the same MDX file/chunk.
    lower = text.lower()
    py = ":::python" in lower or "```python" in lower
    js = ":::js" in lower or "```typescript" in lower or "```javascript" in lower
    if py and not js:
        return "python"
    if js and not py:
        return "javascript"
    return None  # Mixed or language-neutral docs are not penalized.


def preference_bonus(source: str, text: str, product: str | None, language: str | None,
                     strength: float = PREFERENCE_STRENGTH,
                     metadata_language: str | None = None,
                     metadata_product: str | None = None) -> float:
    """Small priors applied in *logit space*, not directly to probabilities."""
    p = metadata_product if metadata_product in {"langchain", "langgraph", "langsmith", "deepagents"} else source_product(source)
    # New MDX parser records language explicitly. Use it before heuristics that
    # inspect ```python / :::python (old indexed data may lack this metadata).
    if metadata_language in {"python", "javascript"}:
        lang = metadata_language
    elif metadata_language == "any":
        lang = None
    else:
        lang = source_language(source, text)
    bonus = 0.0
    if product and p:
        if product == p:
            bonus += 0.90
        elif {product, p} <= {"langchain", "langgraph"}:
            bonus -= 0.20  # Closely related frameworks; docs can legitimately cross-reference.
        else:
            bonus -= 1.10
    if language and lang:
        bonus += 0.45 if language == lang else -0.75
    return strength * bonus


def score_to_logit(score: float) -> float:
    """BGE CrossEncoder usually returns sigmoid scores; accept raw logits as well."""
    if 0.0 <= score <= 1.0:
        p = min(max(score, 1e-6), 1.0 - 1e-6)
        return math.log(p / (1.0 - p))
    return score


def apply_preferences(reranked: list[dict[str, Any]], product: str | None,
                      language: str | None, strength: float = 1.0) -> list[dict[str, Any]]:
    """Reorder existing scored results WITHOUT running the cross-encoder again."""
    adjusted = []
    for r in reranked:
        row = dict(r)
        row["pref_bonus"] = preference_bonus(
            row.get("source", ""), row.get("text", ""), product, language, strength,
            metadata_language=row.get("language"), metadata_product=row.get("product"),
        )
        row["ranking_score"] = score_to_logit(row["rerank_score"]) + row["pref_bonus"]
        adjusted.append(row)
    return sorted(adjusted, key=lambda r: (-r["ranking_score"], -r["rerank_score"], r["id"]))


def historical_filter(holdout):
    from qdrant_client import models
    def equal(key, value):
        return models.FieldCondition(key=key, match=models.MatchValue(value=value))

    excluded = [equal(key, holdout["pr_url"]) for key in ("pr_url", "linked_pr", "source_url")]
    excluded.extend(equal(key, holdout["issue_url"]) for key in ("issue_url", "url", "source_url"))
    excluded.append(equal("commit_sha", holdout["commit_sha"]))
    excluded.append(models.Filter(must=[equal("repository_key", holdout["repository"].lower()),
                                        equal("issue_number", holdout["issue_number"])]))
    return models.Filter(must=[models.FieldCondition(key="available_ts", range=models.Range(lt=holdout["cutoff"]))],
                         must_not=excluded)


class CandidateRanker:
    def __init__(self):
        import torch
        from sentence_transformers import CrossEncoder

        device = "cuda:0" if torch.cuda.is_available() else "cpu"
        self.reranker = CrossEncoder(RERANK_MODEL, device=device, max_length=512)

    def rerank(self, query: str, candidates: list, top_k: int | None = None) -> list[dict[str, Any]]:
        candidates = [p for p in candidates if (p.payload or {}).get("text")]
        if not candidates:
            return []
        pairs = [(query, p.payload["text"]) for p in candidates]
        scores = np.asarray(self.reranker.predict(
            pairs, batch_size=8, show_progress_bar=False, convert_to_numpy=True
        )).reshape(-1)
        order = np.argsort(-scores)
        rows = []
        for i in order:
            p = candidates[int(i)]
            rows.append({
                **{key: p.payload[key] for key in ("evidence_type", "repository", "issue_number",
                   "issue_url", "pr_url", "pr_number", "commit_sha") if key in p.payload},
                "id": str(p.id),
                "title": p.payload.get("title", ""),
                "section": p.payload.get("section", ""),
                "source": p.payload.get("source", ""),
                "source_url": p.payload.get("source_url", ""),
                "language": p.payload.get("language"),
                "product": p.payload.get("product"),
                "text": p.payload["text"],
                "rerank_score": float(scores[int(i)]),
                "retrieval_score": float(p.score) if getattr(p, "score", None) is not None else None,
            })
        return rows if top_k is None else rows[:top_k]

    def rank_candidates(self, query, candidates, linked_ids, top_k, product, language, strength):
        scored = self.rerank(query, candidates)
        p, lang = infer_query_preferences(query, product, language)
        ranked = apply_preferences(scored, p, lang, strength)
        by_id = {row["id"]: row for row in ranked}
        ordered = {}
        for row in ranked:
            ordered.setdefault(row["id"], row)
            partner = linked_ids.get(row["id"])
            if partner in by_id:
                ordered.setdefault(partner, by_id[partner])
        return list(ordered.values())[:top_k]


class HybridDocumentSearcher(CandidateRanker):
    def __init__(self, *, with_issues=False, collection=None, qdrant_url=None, holdout=None, load_reranker=True,
                 repository=None, issue_collection=RESOLVED, solution_collection=SOLUTIONS, dense_only=False):
        import torch
        from qdrant_client import QdrantClient
        from sentence_transformers import SentenceTransformer

        self.client = QdrantClient(url=qdrant_url or QDRANT_URL, timeout=120)
        self.collection = collection or COLLECTION
        self.query_filter = historical_filter(holdout) if holdout is not None else None
        self.issue_collection = issue_collection
        self.solution_collection = solution_collection
        if repository:
            from qdrant_client import models
            conditions = [models.FieldCondition(key="repository_key", match=models.MatchValue(value=repository.lower()))]
            if self.query_filter:
                conditions.append(self.query_filter)
            self.query_filter = models.Filter(must=conditions)
        names = [self.collection, issue_collection, solution_collection] if with_issues else [self.collection]
        self.collections = [name for name in dict.fromkeys(names) if self.client.collection_exists(name)]
        if not self.collections:
            raise RuntimeError("No searchable Qdrant collections. Index documentation or GitHub Issues first.")
        self.bm25 = None
        if not dense_only:
            from fastembed import SparseTextEmbedding
            for name in self.collections:
                info = self.client.get_collection(name)
                if SPARSE_NAME not in (info.config.params.sparse_vectors or {}):
                    raise RuntimeError(f"BM25 field missing in {name}")
            self.bm25 = SparseTextEmbedding(model_name=SPARSE_MODEL, language="english")
        device = "cuda:0" if torch.cuda.is_available() else "cpu"
        self.dense = SentenceTransformer(DENSE_MODEL, device=device)
        self.dense.max_seq_length = 512
        if load_reranker:
            super().__init__()
        print("Models loaded on", device)

    def vectors(self, query: str):
        from qdrant_client import models
        dense = self.dense.encode(query, normalize_embeddings=True).tolist()
        if self.bm25 is None:
            return dense, None
        sparse_emb = next(iter(self.bm25.query_embed(query)))
        sparse = None
        if len(sparse_emb.indices):
            sparse = models.SparseVector(indices=sparse_emb.indices.tolist(),
                                         values=sparse_emb.values.astype(float).tolist())
        return dense, sparse

    def retrieve(self, query: str, mode: str = "hybrid", limit: int = CANDIDATE_LIMIT,
                 prepared_vectors=None, collection=None):
        from qdrant_client import models
        dense, sparse = prepared_vectors if prepared_vectors is not None else self.vectors(query)
        collection = collection or self.collection
        restriction = getattr(self, "query_filter", None)
        if mode == "dense" or sparse is None and mode in {"sparse", "hybrid"}:
            return self.client.query_points(collection_name=collection, query=dense,
                                            limit=limit, with_payload=True, query_filter=restriction).points
        if mode == "sparse":
            return self.client.query_points(collection_name=collection, query=sparse,
                                            using=SPARSE_NAME, limit=limit,
                                            with_payload=True, query_filter=restriction).points
        if mode != "hybrid":
            raise ValueError("mode must be dense, sparse, or hybrid")
        return self.client.query_points(
            collection_name=collection,
            prefetch=[
                models.Prefetch(query=dense, limit=max(limit, BRANCH_LIMIT), filter=restriction),
                models.Prefetch(query=sparse, using=SPARSE_NAME, limit=max(limit, BRANCH_LIMIT), filter=restriction),
            ],
            query=models.FusionQuery(fusion=models.Fusion.RRF),
            limit=limit, with_payload=True, query_filter=restriction,
        ).points

    def collect_candidates(self, query, mode, candidate_k):
        issues = getattr(self, "issue_collection", RESOLVED)
        solutions = getattr(self, "solution_collection", SOLUTIONS)
        vectors = self.vectors(query)
        candidates = {}
        linked_ids = {}
        for name in self.collections:
            for point in self.retrieve(query, mode, candidate_k, vectors, name):
                payload = point.payload
                if name == issues:
                    payload.update(evidence_type="resolved_issue", issue_url=payload["url"], pr_url=payload["linked_pr"])
                    if solutions in self.collections and payload["pr_url"]:
                        linked_ids[str(point.id)] = solution_id(payload["issue_url"], payload["pr_url"])
                candidates[str(point.id)] = point
        missing = set(linked_ids.values()) - candidates.keys()
        if missing:
            if getattr(self, "query_filter", None) is None:
                partners = self.client.retrieve(solutions, ids=list(missing), with_payload=True, with_vectors=False)
            else:
                from qdrant_client import models
                condition = models.Filter(must=[self.query_filter, models.HasIdCondition(has_id=list(missing))])
                partners, _ = self.client.scroll(solutions, scroll_filter=condition, limit=len(missing),
                                                 with_payload=True, with_vectors=False)
            for point in partners:
                candidates[str(point.id)] = point
        return list(candidates.values()), linked_ids

    def search(self, query: str, mode: str = "hybrid", top_k: int = 5,
               product: str = "auto", language: str = "auto", strength: float = 1.0,
               candidate_k: int = CANDIDATE_LIMIT) -> list[dict[str, Any]]:
        points, linked_ids = self.collect_candidates(query, mode, candidate_k)
        return self.rank_candidates(query, points, linked_ids, top_k, product, language, strength)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("query", nargs="*", help="Question to search")
    parser.add_argument("--product", default="auto", choices=["auto", "any", "langchain", "langgraph", "langsmith", "deepagents"])
    parser.add_argument("--language", default="auto", choices=["auto", "any", "python", "javascript"])
    parser.add_argument("--strength", type=float, default=1.0)
    parser.add_argument("--with-issues", action="store_true", help="Include resolved Issues and merged PR evidence")
    parser.add_argument("--mode", choices=["dense", "sparse", "hybrid"], default="hybrid")
    args = parser.parse_args()
    if args.strength < 0:
        parser.error("--strength must be nonnegative")
    query = " ".join(args.query) or "How can I add custom tools to a LangChain agent in Python?"
    p, lang = infer_query_preferences(query, args.product, args.language)
    print(f"Preferences: product={p or 'any'}, language={lang or 'any'}")
    searcher = HybridDocumentSearcher(with_issues=args.with_issues, dense_only=args.mode == "dense")
    rows = searcher.search(query, mode=args.mode, product=args.product,
                           language=args.language, strength=args.strength)
    for rank, row in enumerate(rows, 1):
        print(f"\n{rank}. {row['title']} | {row['section']}")
        print("Source:", row['source_url'])
        print(f"Reranker={row['rerank_score']:.4f}  Preference bonus={row['pref_bonus']:.2f}")
        print("Text:", row['text'][:800])


if __name__ == "__main__":
    main()
