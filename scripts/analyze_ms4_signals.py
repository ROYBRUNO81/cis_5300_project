"""Compare confidence signals against the AI acceptability labels (CPU).

Our literature review promised three scores: average token probability, P(True) (Kadavath et al., 2022) and an NLI
evidence check, compared with Brier, ECE and risk-coverage across our three domains. This adds sample agreement and
an unsupported-number check. Maps are fit on dev and tested on test; intervals resample papers. Length is always
known, so each signal is also tested on top of length.

    python scripts/analyze_ms4_signals.py
"""
from itertools import combinations
import json
import re
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT / 'scripts'), str(ROOT)]
from analyze_ms4_labels import auroc, fit_many, sheet
from common import mean, write_json
from explore_ms4_low_confidence import brier, data, ece, interval, load

FOLDER = ROOT / 'results/ms4-signals'


def numbers(text):
    return set(re.findall(r'\d+(?:[.,]\d+)*', text))


signals = ['probability', 'consistency', 'entailment', 'no_contradiction', 'numbers_supported']
for split, rows in data.items():
    text, gold = sheet(f'ai-{split}-150.csv'), load(f'data/processed/{split}.jsonl')
    nli = load(f'results/ms4-signals/{split}-nli.jsonl')
    evaluators = {}
    for size in ('1.5b', '7b'):
        if all((FOLDER / f'{s}-self-eval-{size}.jsonl').exists() for s in data):
            evaluators[size] = load(f'results/ms4-signals/{split}-self-eval-{size}.jsonl')
    for r in rows:
        t = text[r['id']]
        r['domain'] = gold[r['id']]['domain']
        r['good'], r['error'] = float(t['acceptable']), t['error_type']
        r['entailment'], r['no_contradiction'] = nli[r['id']]['entailment'], 1 - nli[r['id']]['contradiction']
        r['numbers_supported'] = float(not numbers(t['model_continuation']) - numbers(t['prefix'] + ' ' + t['retrieved_passage']))
        for size, values in evaluators.items():
            for k in ('p_true', 'p_true_samples'):
                r[f'{k}_{size}'] = values[r['id']][k]
                if f'{k}_{size}' not in signals:
                    signals.append(f'{k}_{size}')

dev, test = data['dev'], data['test']
length = lambda r: [float(r['length'] == 30), float(r['length'] == 60)]
good = lambda s: [r['good'] for r in s]
base = mean(good(dev))
report = {'constant_brier': brier([base] * len(test), good(test)), 'signals': {}}


def model(name, features):
    f = fit_many([features(r) for r in dev], good(dev))
    for r in test:
        r['p_' + name] = f(features(r))
    p = [r['p_' + name] for r in test]
    order = sorted(test, key=lambda r: -r['p_' + name])
    return {'test_auroc': auroc(p, good(test)), 'brier': brier(p, good(test)), 'ece5': ece(p, good(test)),
            'acceptable_at_coverage': {c: mean(good(order[:round(c * len(test))])) for c in (0.1, 0.2, 0.3, 0.5, 1.0)}}


def versus_length(name):
    return {'auroc_ci95': interval(test, lambda s: auroc([r['p_' + name] for r in s], good(s)) - auroc([r['p_length'] for r in s], good(s))),
            'brier_ci95': interval(test, lambda s: mean([(r['p_' + name] - r['good']) ** 2 - (r['p_length'] - r['good']) ** 2 for r in s]))}


report['length'] = model('length', length)
for k in signals:
    out = report['signals'][k] = {
        'raw_auroc': {s: {'value': auroc([r[k] for r in rows], good(rows)),
                          'ci95': interval(rows, lambda z: auroc([r[k] for r in z], good(z)))} for s, rows in data.items()},
        'calibrated_alone': model(k, lambda r: [r[k]]),
        'with_length': model('length_' + k, lambda r: length(r) + [r[k]])}
    out['with_length_minus_length'] = versus_length('length_' + k)
    out['by_domain_test_auroc'] = {d: auroc([r[k] for r in test if r['domain'] == d], good([r for r in test if r['domain'] == d]))
                                   for d in ('nlp', 'ml', 'cv')}


def dev_cv_brier(keys, folds=10):
    """Out-of-fold Brier on dev, keeping each paper in one fold."""
    papers = sorted({r['paper'] for r in dev}); total = 0.0
    for k in range(folds):
        held = set(papers[k::folds])
        train, rest = [r for r in dev if r['paper'] not in held], [r for r in dev if r['paper'] in held]
        f = fit_many([length(r) + [r[x] for x in keys] for r in train], good(train), steps=600)
        total += sum((f(length(r) + [r[x] for x in keys]) - r['good']) ** 2 for r in rest)
    return total / len(dev)


# choose the final score on dev only: length plus up to three signals
choices = {' + '.join(('length',) + c): (dev_cv_brier(c), c) for n in range(4) for c in combinations(signals, n)}
best = min(choices, key=lambda k: choices[k][0])
COMBINED = list(choices[best][1])
report['dev_selection'] = {'chosen': best, 'top5': [[k, choices[k][0]] for k in sorted(choices, key=lambda k: choices[k][0])[:5]],
                           'length_only': choices['length'][0]}
report['combined'] = {'features': ['length'] + COMBINED, **model('combined', lambda r: length(r) + [r[k] for k in COMBINED])}
report['combined']['minus_length'] = versus_length('combined')
report['combined']['brier_minus_constant_ci95'] = interval(test, lambda s: mean([(r['p_combined'] - r['good']) ** 2 - (base - r['good']) ** 2 for r in s]))
report['combined']['by_domain'] = {d: {'n': len(g), 'acceptable': mean(good(g)), 'predicted': mean([r['p_combined'] for r in g]),
                                       'auroc': auroc([r['p_combined'] for r in g], good(g)), 'brier': brier([r['p_combined'] for r in g], good(g))}
                                   for d in ('nlp', 'ml', 'cv') for g in [[r for r in test if r['domain'] == d]]}
report['samples_minus_no_samples_auroc'] = {k: {
    s: {'value': auroc([r['p_true_samples_' + k] for r in rows], good(rows)) - auroc([r['p_true_' + k] for r in rows], good(rows)),
        'ci95': interval(rows, lambda z: auroc([r['p_true_samples_' + k] for r in z], good(z)) - auroc([r['p_true_' + k] for r in z], good(z)))}
    for s, rows in data.items()} for k in evaluators}
report['unsupported_numbers'] = {s: {
    'flagged': sum(not r['numbers_supported'] for r in rows), 'flagged_acceptable': int(sum(r['good'] for r in rows if not r['numbers_supported'])),
    'unflagged_acceptable_rate': mean([r['good'] for r in rows if r['numbers_supported']]),
    'invented_flagged': [sum(r['error'] == 'invented' and not r['numbers_supported'] for r in rows), sum(r['error'] == 'invented' for r in rows)],
    'flagged_with_rouge_at_least_0.2': sum(not r['numbers_supported'] and r['rougeL'] >= 0.2 for r in rows)} for s, rows in data.items()}

if __name__ == '__main__':
    write_json(FOLDER / 'signal-analysis.json', report)
    ci = lambda v: f'[{v[0]:+.3f}, {v[1]:+.3f}]'
    L = report['length']
    print(f"constant brier {report['constant_brier']:.3f}; length auroc {L['test_auroc']:.3f} brier {L['brier']:.3f} ece {L['ece5']:.3f}")
    for k, v in report['signals'].items():
        a, c, w, d = v['raw_auroc'], v['calibrated_alone'], v['with_length'], v['with_length_minus_length']
        print(f"{k:20} raw dev {a['dev']['value']:.3f} test {a['test']['value']:.3f} {ci(a['test']['ci95'])} brier {c['brier']:.3f} | +length auroc {w['test_auroc']:.3f} {ci(d['auroc_ci95'])} brier {w['brier']:.3f} {ci(d['brier_ci95'])}",
              {x: round(y, 2) for x, y in v['by_domain_test_auroc'].items()})
    print(json.dumps({k: report[k] for k in ('dev_selection', 'combined', 'samples_minus_no_samples_auroc', 'unsupported_numbers')}, indent=1))
