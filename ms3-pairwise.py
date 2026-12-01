"""Evaluate a within-example passage ranker using saved Qwen teacher labels."""
import argparse
from collections import Counter
import hashlib
from itertools import combinations
import re

import numpy as np

from common import read_jsonl, write_json

CONTENT_FEATURES = ('rare_overlap', 'rare_novelty', 'capitalized_overlap', 'capitalized_novelty')
OLD_FEATURES = ('bm25_rank', 'dense_rank', 'recency', 'bm25_score', 'dense_score', 'context_fraction')


def content_features(prefix, passage, context):
    def words(text):
        return set(re.findall(r'[^\W\d_][\w-]{4,}', text.casefold()))
    prefix_terms, passage_terms = words(prefix), words(passage)
    frequencies = Counter(term for text in context for term in words(text))
    weights = {t: np.log1p(len(context) / max(1, frequencies[t])) for t in passage_terms}
    overlap = sum(weights[t] for t in sorted(prefix_terms & passage_terms))
    novel = sum(weights[t] for t in sorted(passage_terms - prefix_terms))
    def acronyms(text):
        return set(re.findall(r'\b[A-Z][A-Z0-9-]{1,}\b', text))
    q, p = acronyms(prefix), acronyms(passage)
    return [float(overlap / max(1, len(prefix_terms))),
            float(novel / max(1, len(passage_terms))),
            len(q & p), len(p - q)]


def fit(rows):
    all_features = np.asarray([c['x'] for row in rows for c in row])
    scale = all_features.std(axis=0)
    scale[scale == 0] = 1
    differences = []
    for row in rows:
        for a, b in combinations(row, 2):
            if a['utility'] != b['utility']:
                a, b = (a, b) if a['utility'] > b['utility'] else (b, a)
                differences.append((np.asarray(a['x']) - b['x']) / scale)
    x = np.asarray(differences)
    weights = np.zeros(x.shape[1])
    rate = 1 / (0.25 * np.mean(np.sum(x * x, axis=1)) + 0.01)
    for _ in range(400):
        loss_gradient = -(x.T @ (1 / (1 + np.exp(np.clip(x @ weights, -40, 40))))) / len(x)
        weights -= rate * (loss_gradient + 0.01 * weights)
    return {'scale': scale.tolist(), 'weights': weights.tolist()}


def choose(model, row):
    weights = np.asarray(model['weights']) / model['scale']
    return max(row, key=lambda c: np.asarray(c['x']) @ weights)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--train', default='data/processed/train.jsonl')
    parser.add_argument('--labels', default='results/ms3-utility/train-utility-labels.jsonl')
    parser.add_argument('--output', default='results/ms3-utility/pairwise-cv.json')
    args = parser.parse_args()
    dataset = {r['example_id']: r for r in read_jsonl(args.train)}
    rows = read_jsonl(args.labels)
    ids = sorted({r['paper_id'] for r in rows}, key=lambda p: hashlib.sha256(p.encode()).digest())
    folds = {p: i % 5 for i, p in enumerate(ids)}
    examples = []
    for row in rows:
        example = dataset[row['example_id']]
        assert row['paper_id'] == example['paper_id']
        context = {p['paragraph_index']: p['text'] for p in example['context']
                   if p['paragraph_index'] < example['paragraph_index']}
        candidates = []
        for candidate in row['candidates']:
            f = content_features(example['prefix'], context[candidate['paragraph_index']], list(context.values()))
            candidates.append({**candidate, 'x': candidate['features'] + f})
        candidates.append({'utility': 0, 'paragraph_index': None, 'bm25_top1': False,
                           'x': [0.0] * (len(OLD_FEATURES) + len(CONTENT_FEATURES))})
        examples.append((row['example_id'], row['paper_id'], candidates))
    results = []
    for fold in range(5):
        model = fit([cs for _, p, cs in examples if folds[p] != fold])
        for example_id, paper, cs in examples:
            if folds[paper] != fold:
                continue
            winner = choose(model, cs)
            bm = next(c for c in cs if c['bm25_top1'])
            results.append({'example_id': example_id, 'paper_id': paper, 'fold': fold,
                            'pairwise': winner['utility'], 'bm25': bm['utility'],
                            'oracle': max(c['utility'] for c in cs),
                            'selected': winner['paragraph_index'], 'bm25_selected': bm['paragraph_index']})
    means = {k: float(np.mean([r[k] for r in results])) for k in ('pairwise', 'bm25', 'oracle')}
    write_json(args.output, {'features': OLD_FEATURES + CONTENT_FEATURES, 'mean_utility': means,
                             'beats_bm25': means['pairwise'] > means['bm25'], 'rows': results})
    print(means)


if __name__ == '__main__':
    main()
