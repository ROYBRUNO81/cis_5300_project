"""Calibration and low-confidence analysis on the AI labels (CPU).

Maps are fit on dev and tested on test. CIs resample papers. If the human sheets are filled in,
also reports human-human and AI-human agreement on the shared 30.

    python scripts/analyze_ms4_labels.py
"""
from collections import Counter
import csv
import json
import math
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / 'scripts'))
sys.path.insert(0, str(ROOT))
from common import mean, write_json
from explore_ms4_low_confidence import brier, data, ece, fit, interval

LABELS = ROOT / 'results/ms4-labels'


def sheet(name):
    return {r['example_id']: r for r in csv.DictReader((LABELS / name).open(encoding='utf-8-sig'))}


def auroc(score, label):
    pos, neg = [s for s, y in zip(score, label) if y], [s for s, y in zip(score, label) if not y]
    if not pos or not neg:
        return float('nan')
    return sum((p > n) + 0.5 * (p == n) for p in pos for n in neg) / (len(pos) * len(neg))


def fit_many(x, y, ridge=1e-3, steps=4000, rate=0.3):
    """Logistic regression on standardized features by gradient descent (standard library)."""
    stats = [(mean(c), mean([(v - mean(c)) ** 2 for v in c]) ** 0.5) for c in zip(*x)]
    z = [[1.0] + [(v - m) / s for v, (m, s) in zip(row, stats)] for row in x]; w = [0.0] * len(z[0])
    prob = lambda row: 1 / (1 + math.exp(-sum(a * b for a, b in zip(w, row))))
    for _ in range(steps):
        residual = [t - prob(row) for row, t in zip(z, y)]
        for j in range(len(w)):
            w[j] += rate * (mean([e * row[j] for e, row in zip(residual, z)]) - (ridge * w[j] if j else 0))
    return lambda row: prob([1.0] + [(v - m) / s for v, (m, s) in zip(row, stats)])


def kappa(a, b):
    agree = mean([x == y for x, y in zip(a, b)]); pa, pb = mean(a), mean(b)
    chance = pa * pb + (1 - pa) * (1 - pb)
    return {'n': len(a), 'agreement': agree, 'kappa': (agree - chance) / (1 - chance) if chance < 1 else None}


def main():
    report = {}
    for split, rows in data.items():
        ai, enough = sheet(f'ai-{split}-150.csv'), sheet(f'ai-{split}-sufficiency.csv')
        for r in rows:
            r['good'] = float(ai[r['id']]['acceptable']); r['error'] = ai[r['id']]['error_type']
            r['enough'] = enough[r['id']]['sufficiency']
    for split, rows in data.items():
        get = lambda s, k: [r[k] for r in s]
        out = report[split] = {'acceptable_rate': mean(get(rows, 'good')),
                               'acceptable_by_length': {n: mean([r['good'] for r in rows if r['length'] == n]) for n in (10, 30, 60)},
                               'error_types': dict(Counter(get(rows, 'error')).most_common()),
                               'sufficiency': dict(Counter(get(rows, 'enough')))}
        out['auroc'] = {k: {'value': auroc(get(rows, k), get(rows, 'good')),
                            'ci95': interval(rows, lambda s: auroc(get(s, k), get(s, 'good')))}
                        for k in ('probability', 'consistency', 'rougeL', 'bertscore')}
        out['auroc']['length_only'] = {'value': auroc([-r['length'] for r in rows], get(rows, 'good'))}
        out['auroc_consistency_minus_probability_ci95'] = interval(
            rows, lambda s: auroc(get(s, 'consistency'), get(s, 'good')) - auroc(get(s, 'probability'), get(s, 'good')))
        out['auroc_within_length'] = {n: {k: auroc([r[k] for r in rows if r['length'] == n], [r['good'] for r in rows if r['length'] == n])
                                         for k in ('probability', 'consistency')} for n in (10, 30, 60)}
        low, high = ([r for r in rows if r['group'] == g] for g in ('low', 'high'))
        rate = lambda s, test: mean([float(test(r)) for r in s]) if s else float('nan')
        out['low_vs_high'] = {}
        for name, test in {'acceptable': lambda r: r['good'], 'passage_none': lambda r: r['enough'] == 'none',
                           'passage_full': lambda r: r['enough'] == 'full'}.items():
            out['low_vs_high'][name] = {'low': rate(low, test), 'high': rate(high, test), 'high_minus_low_ci95': interval(
                rows, lambda s: rate([r for r in s if r['group'] == 'high'], test) - rate([r for r in s if r['group'] == 'low'], test))}
        out['low_error_types'] = dict(Counter(get(low, 'error')).most_common())
        bad = [r for r in rows if r['rougeL'] < 0.2]
        out['low_rouge_but_acceptable'] = [int(sum(get(bad, 'good'))), len(bad)]
        out['high_rouge_but_unacceptable'] = [sum(r['rougeL'] >= 0.2 and not r['good'] for r in rows), len(rows) - len(bad)]
        out['low_confidence_low_rouge_but_acceptable'] = [int(sum(r['good'] for r in low if r['rougeL'] < 0.2)), sum(r['rougeL'] < 0.2 for r in low)]
        out['acceptable_by_sufficiency'] = {k: [mean([r['good'] for r in rows if r['enough'] == k]), sum(r['enough'] == k for r in rows)]
                                           for k in ('none', 'partial', 'full') if any(r['enough'] == k for r in rows)}

    dev, test = data['dev'], data['test']
    y = [r['good'] for r in test]; base = mean([r['good'] for r in dev]); out = report['calibration_test'] = {}
    for r in test:
        r['p_constant'] = base
    for k in ('probability', 'consistency'):
        f = fit([r[k] for r in dev], [r['good'] for r in dev])
        for r in test:
            r['p_' + k] = f(r[k])
        order = sorted(test, key=lambda r: r['p_' + k])
        out[k] = {'raw_brier': brier([r[k] for r in test], y), 'raw_ece5': ece([r[k] for r in test], y),
                  'ece5': ece([r['p_' + k] for r in test], y),
                  'reliability': [{'predicted': mean([r['p_' + k] for r in order[i * 30:i * 30 + 30]]),
                                   'observed': mean([r['good'] for r in order[i * 30:i * 30 + 30]])} for i in range(5)],
                  'coverage_acceptable': {c: mean([r['good'] for r in order[::-1][:round(c * 150)]]) for c in (0.1, 0.2, 0.3, 0.5, 1.0)}}
    for k in ('constant', 'probability', 'consistency'):
        score = lambda s, k=k: brier([r['p_' + k] for r in s], [r['good'] for r in s])
        out.setdefault(k, {}).update(brier=score(test), brier_minus_constant_ci95=interval(test, lambda s: score(s) - brier([base] * len(s), [r['good'] for r in s])))
    out['consistency']['brier_minus_probability_ci95'] = interval(test, lambda s: mean(
        [(r['p_consistency'] - r['good']) ** 2 - (r['p_probability'] - r['good']) ** 2 for r in s]))

    # does agreement add anything once length is known? Length is always known: the writer asks for it.
    onehot = lambda r: [float(r['length'] == 30), float(r['length'] == 60)]
    MODELS = {'length': onehot, 'length_probability': lambda r: onehot(r) + [r['probability']],
              'length_consistency': lambda r: onehot(r) + [r['consistency']]}
    for name, features in MODELS.items():
        f = fit_many([features(r) for r in dev], [r['good'] for r in dev])
        for r in test:
            r['p_' + name] = f(features(r))
        p = [r['p_' + name] for r in test]; order = sorted(test, key=lambda r: -r['p_' + name])
        out[name] = {'auroc': auroc(p, y), 'brier': brier(p, y), 'ece5': ece(p, y),
                     'top30_acceptable': mean([r['good'] for r in order[:45]])}
        if name != 'length':
            out[name]['auroc_minus_length_ci95'] = interval(test, lambda s, n=name: auroc([r['p_' + n] for r in s], [r['good'] for r in s])
                                                            - auroc([r['p_length'] for r in s], [r['good'] for r in s]))
            out[name]['brier_minus_length_ci95'] = interval(test, lambda s, n=name: mean(
                [(r['p_' + n] - r['good']) ** 2 - (r['p_length'] - r['good']) ** 2 for r in s]))
    out['length']['brier_minus_constant_ci95'] = interval(test, lambda s: mean(
        [(r['p_length'] - r['good']) ** 2 - (base - r['good']) ** 2 for r in s]))

    a, b, ai = sheet('rater-a-30.csv'), sheet('rater-b-30.csv'), sheet('ai-test-150.csv')
    done = lambda s: {e: float(r['acceptable']) for e, r in s.items() if r['acceptable'].strip() in ('0', '1')}
    raters = {'sheila': done(a), 'bruno': done(b), 'ai': done(ai)}
    if (LABELS / 'ai-repeat-30.csv').exists():
        raters['ai_repeat'] = done(sheet('ai-repeat-30.csv'))
    report['agreement'] = {}
    for x, z in (('sheila', 'bruno'), ('ai', 'sheila'), ('ai', 'bruno'), ('ai', 'ai_repeat')):
        both = sorted(raters[x].keys() & raters.get(z, {}).keys() & a.keys())
        if both:
            report['agreement'][f'{x}-{z}'] = kappa([raters[x][e] for e in both], [raters[z][e] for e in both])
    write_json(ROOT / 'results/ms4-labels/label-analysis.json', report)
    print(json.dumps(report, indent=1))


if __name__ == '__main__':
    main()
