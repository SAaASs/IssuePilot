"""Evaluate IssuePilot documentation retrieval with *human-verified* relevant sources.

Workflow:
  python evaluate_retrieval.py prepare      # runs 20 queries, caches rankings, creates qrels draft
  python evaluate_retrieval.py annotate     # choose relevant pages after reading snippets/links
  python evaluate_retrieval.py evaluate     # Recall@30 and MRR@10; skipped unanswered qrels

You can annotate a single question with:
  python evaluate_retrieval.py annotate --qid 4

IMPORTANT: 'relevant_sources' contain source paths (e.g. src/oss/langchain/tools.mdx),
NOT chunk IDs. Scores are document/page level. All chunks from a source count as one page.
Unreviewed questions are excluded from reported metrics. Relevant pages must be manually
verified; top-1 retrieval is not a ground-truth relevance judgment.
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path
from statistics import mean

from hybrid_search_docs_v2 import (
    HybridDocumentSearcher, apply_preferences, infer_query_preferences,
)

BASE = Path(__file__).resolve().parent
QUERY_FILE = BASE / 'retrieval_queries_20.json'
RUNS_FILE = BASE / 'retrieval_runs.json'
QRELS_FILE = BASE / 'retrieval_qrels.json'
RESULTS_FILE = BASE / 'retrieval_metrics.json'
CANDIDATE_K = 30


def save_json(path, content):
    temp = path.with_suffix('.tmp')
    temp.write_text(json.dumps(content, ensure_ascii=False, indent=2), encoding='utf-8')
    temp.replace(path)


def read_json(path):
    return json.loads(path.read_text(encoding='utf-8'))


def unique_source_order(rows, k):
    """Keep each document once; k is measured in *chunks*, not unique documents."""
    sources = []
    seen = set()
    for row in rows[:k]:
        src = row.get('source', '')
        if src and src not in seen:
            sources.append(src)
            seen.add(src)
    return sources


def recall_at_k(rows, relevant, k=30):
    gold = set(relevant)
    if not gold:
        raise ValueError('Recall needs at least one verified relevant source')
    return len(set(unique_source_order(rows, k)) & gold) / len(gold)


def mrr_at_k(rows, relevant, k=10):
    gold = set(relevant)
    if not gold:
        raise ValueError('MRR needs at least one verified relevant source')
    for rank, row in enumerate(rows[:k], 1):
        if row.get('source') in gold:
            return 1.0 / rank
    return 0.0


def hit_at_k(rows, relevant, k=30):
    return float(bool(set(unique_source_order(rows, k)) & set(relevant)))


def pack_points(points):
    return [
        {'id': str(p.id), 'source': (p.payload or {}).get('source', ''),
         'title': (p.payload or {}).get('title', ''),
         'section': (p.payload or {}).get('section', ''),
         'text': (p.payload or {}).get('text', '')[:450],
         'source_url': (p.payload or {}).get('source_url', ''),
         'score': float(p.score)} for p in points
    ]


def pack_reranked(rows):
    return [{key: row.get(key) for key in
             ('id', 'source', 'title', 'section', 'source_url', 'rerank_score',
              'retrieval_score', 'pref_bonus', 'ranking_score')}
            for row in rows]


def prepare():
    if not QUERY_FILE.is_file():
        raise FileNotFoundError(f'Missing query file: {QUERY_FILE}')
    questions = read_json(QUERY_FILE)
    if not isinstance(questions, list) or not questions:
        raise ValueError('No test queries in retrieval_queries_20.json')

    searcher = HybridDocumentSearcher()
    runs = []
    for n, item in enumerate(questions, 1):
        query = item['query']
        prefs = item.get('preferences') or {}
        requested_product = prefs.get('product', 'auto')
        requested_language = prefs.get('language', 'auto')
        product, language = infer_query_preferences(query, requested_product, requested_language)
        vectors = searcher.vectors(query)  # One query encoding for all retrieval branches
        dense = searcher.retrieve(query, 'dense', CANDIDATE_K, vectors)
        sparse = searcher.retrieve(query, 'sparse', CANDIDATE_K, vectors)
        hybrid = searcher.retrieve(query, 'hybrid', CANDIDATE_K, vectors)

        dense_scored = searcher.rerank(query, dense)
        hybrid_scored = searcher.rerank(query, hybrid)
        hybrid_preferred = apply_preferences(hybrid_scored, product, language)

        runs.append({
            'id': item['id'], 'query': query,
            'preferences': {'product': product, 'language': language},
            'dense_candidates': pack_points(dense),
            'sparse_candidates': pack_points(sparse),
            'hybrid_candidates': pack_points(hybrid),
            'dense_reranked': pack_reranked(dense_scored),
            'hybrid_reranked': pack_reranked(hybrid_scored),
            'hybrid_preferred': pack_reranked(hybrid_preferred),
        })
        print(f'[{n}/{len(questions)}] {query[:85]}')
        # Write incremental progress, allowing inspection even if interrupted.
        save_json(RUNS_FILE, runs)

    old = {str(x['id']): x for x in read_json(QRELS_FILE)} if QRELS_FILE.is_file() else {}
    qrels = []
    for x in questions:
        earlier = old.get(str(x['id']), {})
        if earlier.get('query') != x['query']:
            earlier = {}  # A changed question must not reuse old relevance judgments.
        qrels.append({
            'id': x['id'], 'query': x['query'],
            'reviewed': earlier.get('reviewed', False),
            'relevant_sources': earlier.get('relevant_sources', []),
            'note': earlier.get('note', ''),
        })
    save_json(QRELS_FILE, qrels)
    print(f'\nSaved ranked results: {RUNS_FILE}')
    print(f'Gold-label template (unreviewed, NOT fabricated): {QRELS_FILE}')
    print('Next: python evaluate_retrieval.py annotate')


def make_pool(run):
    """Show results from multiple systems to reduce (not eliminate) labeling bias."""
    lookup = {}
    prioritized = (
        run['hybrid_preferred'][:20] + run['hybrid_reranked'][:20]
        + run['dense_reranked'][:20]
        + run['hybrid_candidates'][:30]
        + run['dense_candidates'][:30]
        + run['sparse_candidates'][:30]
    )
    for p in prioritized:
        src = p.get('source')
        if src and src not in lookup:
            lookup[src] = p
        # Supplement short rerank outputs with a candidate snippet when possible.
        elif src and not lookup[src].get('text') and p.get('text'):
            lookup[src] = p
    return list(lookup.values())


def annotate(qid=None, show=25):
    if not RUNS_FILE.is_file():
        raise FileNotFoundError('Run prepare first')
    runs = read_json(RUNS_FILE)
    if not QRELS_FILE.is_file():
        raise FileNotFoundError('Missing qrels template; run prepare')
    qrels = read_json(QRELS_FILE)
    by_id = {str(x['id']): x for x in qrels}
    if qid is not None:
        runs = [r for r in runs if str(r['id']) == str(qid)]
        if not runs:
            raise ValueError(f'Unknown qid: {qid}')

    print('Read full source pages as needed. Choose only pages that actually answer the question.')
    print('Input: 1,4,8 = relevant; path:src/oss/...mdx = manual path; s = skip; q = quit.')
    for run in runs:
        entry = by_id[str(run['id'])]
        pool = make_pool(run)
        print(f"\n{'=' * 78}\nQuestion {run['id']}: {run['query']}")
        print('Preferences:', run['preferences'])
        print('Existing gold:', entry['relevant_sources'])
        for i, item in enumerate(pool[:show], 1):
            snippet = item.get('text', '').replace('\n', ' ')
            print(f"[{i:02d}] {item.get('source', '')}  | {item.get('section', '')}")
            if item.get('source_url'):
                print('     ', item['source_url'])
            print('     ', snippet[:180])
        response = input('Relevant item numbers (comma-separated) / path:... / s / q: ').strip()
        if response.lower() == 'q':
            break
        if not response or response.lower() == 's':
            continue
        if response.startswith('path:'):
            paths = [s.strip() for s in response[5:].split(',') if s.strip()]
        else:
            try:
                numbers = [int(s.strip()) for s in response.split(',')]
                paths = [pool[i - 1]['source'] for i in numbers if 1 <= i <= min(len(pool), show)]
                if len(paths) != len(numbers):
                    raise ValueError('one or more item numbers are out of range')
            except ValueError as exc:
                print('Invalid input:', exc)
                continue
        entry['relevant_sources'] = sorted(set(entry['relevant_sources']) | set(paths))
        entry['reviewed'] = bool(entry['relevant_sources'])
        save_json(QRELS_FILE, qrels)
        print('Saved gold:', entry['relevant_sources'])
    print('\nGold file:', QRELS_FILE)


def evaluate():
    if not RUNS_FILE.is_file() or not QRELS_FILE.is_file():
        raise FileNotFoundError('First run prepare and annotate')
    runs = read_json(RUNS_FILE)
    qrels = {str(q['id']): q for q in read_json(QRELS_FILE)}
    systems = {
        'Dense (no rerank)': 'dense_candidates',
        'BM25 (no rerank)': 'sparse_candidates',
        'Hybrid RRF (no rerank)': 'hybrid_candidates',
        'Dense + rerank': 'dense_reranked',
        'Hybrid + rerank': 'hybrid_reranked',
        'Hybrid + rerank + prefs': 'hybrid_preferred',
    }
    summary = {name: {'recall@30': [], 'hit@30': [], 'mrr@10': []} for name in systems}
    details = []
    excluded = []
    for run in runs:
        q = qrels.get(str(run['id']))
        gold = q.get('relevant_sources', []) if q else []
        if not q or not q.get('reviewed') or not gold:
            excluded.append(run['id'])
            continue
        detail = {'id': run['id'], 'query': run['query'], 'gold': gold}
        for name, key in systems.items():
            rows = run[key]
            vals = {
                'recall@30': recall_at_k(rows, gold),
                'hit@30': hit_at_k(rows, gold),
                'mrr@10': mrr_at_k(rows, gold),
            }
            detail[name] = vals
            for metric in vals:
                summary[name][metric].append(vals[metric])
        details.append(detail)
    if not details:
        print('No verified qrels. First annotate pages using: python evaluate_retrieval.py annotate')
        print('You may edit retrieval_qrels.json directly; set reviewed=true and relevant_sources=["src/..."].')
        return
    print(f'\nEVALUATED: {len(details)}/{len(runs)} queries; excluded (unreviewed): {excluded}')
    print(f"{'System':<32} {'Recall@30':>11} {'Hit@30':>9} {'MRR@10':>9}")
    print('-' * 67)
    final = {}
    for name, scores in summary.items():
        final[name] = {metric: round(mean(vals), 4) for metric, vals in scores.items()}
        d = final[name]
        print(f"{name:<32} {d['recall@30']:>11.4f} {d['hit@30']:>9.4f} {d['mrr@10']:>9.4f}")
    save_json(RESULTS_FILE, {'evaluated': len(details), 'excluded': excluded,
                             'metrics': final, 'per_query': details,
                             'notes': 'Source-level qrels; incomplete annotations make recall relative to known relevant pages.'})
    print('Saved:', RESULTS_FILE)
    print('Recall@30 measures found relevant source pages / all KNOWN relevant source pages.')
    print('With only one gold page per query, Recall@30 equals Hit@30.')
    print('MRR@10 measures position of the first relevant chunk in the final ranked list.')
    print('Preference scores affect reranking only; identical candidate pools imply identical Recall@30.')


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('command', choices=['prepare', 'annotate', 'evaluate'])
    parser.add_argument('--qid', type=int, help='Annotate one query ID')
    parser.add_argument('--show', type=int, default=25, help='Candidate pages shown for annotation')
    args = parser.parse_args()
    if args.command == 'prepare':
        prepare()
    elif args.command == 'annotate':
        annotate(qid=args.qid, show=args.show)
    else:
        evaluate()


if __name__ == '__main__':
    main()
