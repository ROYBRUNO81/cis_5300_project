"""Extension 2: evaluate confidence signals and the learned quality predictor (CPU, numpy).

Quality targets per suggestion:
  * rougeL_f1, bertscore_f1 from score.py --per-example (continuous);
  * good = rougeL_f1 >= median ROUGE-L of the TRAIN outputs (binary, fixed before looking at dev/test);
  * acceptable = human 0/1 label from the annotation CSV, when supplied (dev).
Signals (oriented so that higher = more confident, fixed a priori):
  saved_mean_prob, tok_mean_logprob, tok_min_logprob, tok_last_quarter_logprob, -tok_mean_entropy,
  p_true, nli_entail_max, -nli_contra_max, and the learned predictor:
  logistic regression on standardized features, trained ONLY on train-paper outputs.
Reports per split: AUROC (good, acceptable), Spearman (ROUGE-L, BERTScore), selective-prediction
curve (mean ROUGE-L of the most confident x% of suggestions), AURC, and ECE of the learned
probability. 95% CIs resample papers.

    python ms4-confidence-eval.py --features-dir results/ms4-confidence \
        --scores train=runs/ms4/train-frozen-bm25-scores.jsonl \
                 dev=results/ms3-utility/dev-bm25-scores.jsonl \
                 test=results/ms3/test-bm25-default-scores.jsonl \
        --labels results/ms4-confidence/dev-annotation.csv --output results/ms4-confidence/summary.json
"""
import argparse
import csv
from collections import defaultdict
from pathlib import Path
import random

import numpy as np

from common import read_jsonl, write_json

SIGNALS = {
    'saved_mean_prob': 1, 'tok_mean_logprob': 1, 'tok_min_logprob': 1, 'tok_last_quarter_logprob': 1,
    'tok_mean_entropy': -1, 'p_true': 1, 'nli_entail_max': 1, 'nli_contra_max': -1,
}
FEATURES = ['tok_mean_logprob', 'tok_min_logprob', 'tok_last_quarter_logprob', 'tok_mean_entropy',
            'p_true', 'nli_entail_passage', 'nli_contra_passage', 'nli_entail_prefix', 'nli_contra_prefix',
            'target_words', 'prediction_words', 'short', 'numbers', 'novel_numbers', 'citations',
            'passage_copy_rate', 'prefix_copy_rate', 'distinct2', 'has_passage']
COVERAGES = [0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8, 0.9, 1.0]


def auroc(score, label):
    score, label = np.asarray(score, float), np.asarray(label, bool)
    if label.all() or not label.any():
        return float('nan')
    ranks = np.empty(len(score))
    order = np.argsort(score, kind='mergesort')
    sorted_scores = score[order]
    i = 0
    while i < len(score):  # average ranks for ties
        j = i
        while j + 1 < len(score) and sorted_scores[j + 1] == sorted_scores[i]:
            j += 1
        ranks[order[i:j + 1]] = (i + j) / 2 + 1
        i = j + 1
    positives = label.sum()
    return float((ranks[label].sum() - positives * (positives + 1) / 2) / (positives * (len(label) - positives)))


def spearman(a, b):
    def rank(x):
        return np.argsort(np.argsort(x, kind='mergesort'), kind='mergesort').astype(float)
    a, b = rank(np.asarray(a)), rank(np.asarray(b))
    return float(np.corrcoef(a, b)[0, 1])


def selective(score, quality):
    order = np.argsort(-np.asarray(score), kind='mergesort')
    quality = np.asarray(quality)[order]
    curve = {f'{c:.1f}': float(quality[:max(1, round(c * len(quality)))].mean()) for c in COVERAGES}
    cumulative = np.cumsum(quality) / np.arange(1, len(quality) + 1)
    return curve, float(cumulative.mean())  # area under the quality-coverage curve (higher = better)


def ece(probability, label, bins=10):
    probability, label = np.asarray(probability), np.asarray(label, float)
    edges = np.linspace(0, 1, bins + 1)
    total = 0.0
    for low, high in zip(edges[:-1], edges[1:]):
        mask = (probability >= low) & ((probability < high) | (high == 1))
        if mask.any():
            total += mask.mean() * abs(probability[mask].mean() - label[mask].mean())
    return float(total)


def fit_logistic(x, y, l2=1.0, iterations=50):
    x = np.hstack([x, np.ones((len(x), 1))])
    w = np.zeros(x.shape[1])
    penalty = np.full(x.shape[1], l2); penalty[-1] = 0
    for _ in range(iterations):  # Newton's method
        p = 1 / (1 + np.exp(-x @ w))
        gradient = x.T @ (p - y) + penalty * w
        hessian = x.T @ (x * (p * (1 - p))[:, None]) + np.diag(penalty) + 1e-9 * np.eye(len(w))
        w -= np.linalg.solve(hessian, gradient)
    return w


def predict_logistic(w, x):
    return 1 / (1 + np.exp(-(np.hstack([x, np.ones((len(x), 1))]) @ w)))


def paper_bootstrap(rows, statistic, iterations=1000, seed=5300):
    papers = defaultdict(list)
    for index, row in enumerate(rows):
        papers[row['paper_id']].append(index)
    keys, rng, draws = sorted(papers), random.Random(seed), []
    for _ in range(iterations):
        sample = [i for p in (rng.choice(keys) for _ in keys) for i in papers[p]]
        value = statistic(sample)
        if value == value:
            draws.append(value)
    draws.sort()
    return [draws[int(0.025 * len(draws))], draws[int(0.975 * len(draws)) - 1]]


def load(split, features_dir, score_path, labels):
    scores = {r['example_id']: r for r in read_jsonl(score_path)}
    rows = []
    for row in read_jsonl(Path(features_dir) / f'{split}-features.jsonl'):
        s = scores[row['example_id']]
        row.update(rougeL_f1=s['rougeL_f1'], bertscore_f1=s.get('bertscore_f1'))
        if row['example_id'] in labels:
            row['acceptable'] = labels[row['example_id']]
        rows.append(row)
    return rows


def matrix(rows, means):
    return np.array([[row.get(f) if row.get(f) is not None else means[f] for f in FEATURES] for row in rows], float)


def clean(value):
    if isinstance(value, dict):
        return {k: clean(v) for k, v in value.items()}
    if isinstance(value, list):
        return [clean(v) for v in value]
    return None if isinstance(value, float) and value != value else value


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--features-dir', required=True)
    parser.add_argument('--scores', nargs='+', required=True, help='split=path pairs; must include train')
    parser.add_argument('--labels', help='CSV with example_id and acceptable (1/0/yes/no)')
    parser.add_argument('--output', required=True)
    parser.add_argument('--l2', type=float, default=1.0)
    args = parser.parse_args()

    labels = {}
    if args.labels:
        for row in csv.DictReader(open(args.labels)):
            value = row.get('acceptable', '').strip().lower()
            if value in ('1', 'yes', 'y', 'true'):
                labels[row['example_id']] = 1
            elif value in ('0', 'no', 'n', 'false'):
                labels[row['example_id']] = 0
    paths = dict(item.split('=', 1) for item in args.scores)
    data = {split: load(split, args.features_dir, path, labels) for split, path in paths.items()}

    train = data['train']
    threshold = float(np.median([r['rougeL_f1'] for r in train]))
    means = {f: float(np.mean([r[f] for r in train if r.get(f) is not None])) for f in FEATURES}
    x_train = matrix(train, means)
    mu, sd = x_train.mean(0), x_train.std(0) + 1e-9
    y_train = np.array([r['rougeL_f1'] >= threshold for r in train], float)
    weights = fit_logistic((x_train - mu) / sd, y_train, l2=args.l2)
    for split, rows in data.items():
        probability = predict_logistic(weights, (matrix(rows, means) - mu) / sd)
        for row, p in zip(rows, probability):
            row['learned'] = float(p)
            row['good'] = int(row['rougeL_f1'] >= threshold)

    summary = {'good_threshold_rougeL': threshold, 'train_examples': len(train), 'human_labels': len(labels),
               'learned_weights': dict(zip(FEATURES + ['bias'], map(float, weights))), 'splits': {}}
    for split, rows in data.items():
        result = {'n': len(rows), 'good_rate': float(np.mean([r['good'] for r in rows])), 'signals': {}}
        labelled = [r for r in rows if 'acceptable' in r]
        if labelled:
            result['human'] = {'n': len(labelled), 'acceptable_rate': float(np.mean([r['acceptable'] for r in labelled]))}
        for name, sign in {**SIGNALS, 'learned': 1}.items():
            usable = [r for r in rows if r.get(name) is not None]
            if len(usable) < 10:
                continue
            score = [sign * r[name] for r in usable]
            curve, area = selective(score, [r['rougeL_f1'] for r in usable])
            entry = {
                'n': len(usable),
                'auroc_good': auroc(score, [r['good'] for r in usable]),
                'spearman_rougeL': spearman(score, [r['rougeL_f1'] for r in usable]),
                'selective_rougeL': curve, 'area_under_quality_coverage': area,
            }
            if usable[0].get('bertscore_f1') is not None:
                entry['spearman_bertscore'] = spearman(score, [r['bertscore_f1'] for r in usable])
            if split != 'train':
                entry['auroc_good_ci95'] = paper_bootstrap(
                    usable, lambda s: auroc([score[i] for i in s], [usable[i]['good'] for i in s]))
            human = [(sc, r['acceptable']) for sc, r in zip(score, usable) if 'acceptable' in r]
            if len(human) >= 10:
                entry['auroc_human'] = auroc(*zip(*human))
            if name == 'learned':
                entry['ece_good'] = ece([r['learned'] for r in usable], [r['good'] for r in usable])
            result['signals'][name] = entry
        if split != 'train' and 'learned' in result['signals'] and 'saved_mean_prob' in result['signals']:
            base = [r['saved_mean_prob'] for r in rows]
            learned = [r['learned'] for r in rows]
            good = [r['good'] for r in rows]
            result['learned_minus_mean_prob_auroc_ci95'] = paper_bootstrap(rows, lambda s: (
                auroc([learned[i] for i in s], [good[i] for i in s]) - auroc([base[i] for i in s], [good[i] for i in s])))
        summary['splits'][split] = result
        print(f'\n{split} (n={len(rows)}, good rate {result["good_rate"]:.2f})')
        for name, entry in result['signals'].items():
            ci = entry.get('auroc_good_ci95')
            print(f"  {name:26s} AUROC {entry['auroc_good']:.3f}" + (f" [{ci[0]:.3f}, {ci[1]:.3f}]" if ci else '')
                  + f"  rho(R-L) {entry['spearman_rougeL']:+.3f}  R-L@top30% {entry['selective_rougeL']['0.3']:.3f}"
                  + (f"  AUROC(human) {entry['auroc_human']:.3f}" if 'auroc_human' in entry else ''))
    write_json(args.output, clean(summary))
    write_json(Path(args.output).with_name('per-example.json'), clean(
               {s: [{k: r.get(k) for k in ['example_id', 'paper_id', 'rougeL_f1', 'good', 'acceptable', 'learned',
                                            *SIGNALS]} for r in rows] for s, rows in data.items()}))


if __name__ == '__main__':
    main()
