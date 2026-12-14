"""Should a low-confidence system show less text instead of nothing? Rule and labels: scripts/label_ms4_cuts.py (CPU).

    python scripts/analyze_ms4_cuts.py
"""
from collections import Counter
import contextlib
import csv
import io
from itertools import combinations
import json
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT / 'scripts'), str(ROOT)]
from analyze_ms4_labels import auroc, fit_many, sheet
from common import mean, write_json
from explore_ms4_low_confidence import brier, ece, interval, load
with contextlib.redirect_stderr(io.StringIO()):
    from rouge_score import rouge_scorer

SCORER = rouge_scorer.RougeScorer(['rougeL'], use_stemmer=True)
SIGNALS = ['agreement', 'numbers_supported', 'p_true', 'p_true_samples']
first = lambda text, k: ' '.join(text.split()[:k])


def numbers(text):
    import re
    return set(re.findall(r'\d+(?:[.,]\d+)*', text))


def table(split):
    """One row per request and shown length."""
    text, samples, gold = sheet(f'ai-{split}-150.csv'), load(f'results/ms4-lowconf/{split}-samples.jsonl'), load(f'data/processed/{split}.jsonl')
    p_true = {0: load(f'results/ms4-signals/{split}-self-eval-7b.jsonl')}
    for k in (10, 30):
        p_true[k] = load(f'results/ms4-cuts/{split}-self-eval-7b-cut{k}.jsonl')
    with (ROOT / f'results/ms4-cuts/{split}-labels.csv').open(encoding='utf-8-sig') as file:
        labels = list(csv.DictReader(file))
    rows = []
    for x in labels:
        e, k = x['example_id'], int(x['words']); t = text[e]; asked = int(t['target_words'])
        shown, self_eval = first(t['model_continuation'], k), p_true[k if k < asked else 0][e]
        rows.append({'id': e, 'paper': gold[e]['paper_id'], 'domain': gold[e]['domain'], 'asked': asked, 'k': k,
                     'good': float(x['acceptable']), 'error': x['error_type'], 'old': float(t['acceptable']) if k == asked else None,
                     'agreement': mean([SCORER.score(shown, first(s['text'], k))['rougeL'].fmeasure for s in samples[e]['samples']]),
                     'numbers_supported': float(not numbers(shown) - numbers(t['prefix'] + ' ' + t['retrieved_passage'])),
                     'p_true': self_eval['p_true'], 'p_true_samples': self_eval['p_true_samples']})
    return rows


data = {s: table(s) for s in ('dev', 'test')}
dev, test = data['dev'], data['test']
good = lambda s: [r['good'] for r in s]
features = lambda r, keys: [float(r['k'] == 30), float(r['k'] == 60)] + [r[x] for x in keys]


def cv_brier(keys, folds=10):
    papers = sorted({r['paper'] for r in dev}); total = 0.0
    for i in range(folds):
        held = set(papers[i::folds])
        train = [r for r in dev if r['paper'] not in held]
        f = fit_many([features(r, keys) for r in train], good(train), steps=600)
        for r in dev:
            if r['paper'] in held:
                r['cv_' + '+'.join(keys)] = f(features(r, keys))
                total += (r['cv_' + '+'.join(keys)] - r['good']) ** 2
    return total / len(dev)


def decide(options, p, cost=1.0, choices=None):
    """Highest expected value k * (p - cost * (1 - p)); None means show nothing."""
    options = [r for r in options if choices is None or choices(r)]
    if not options:
        return None
    best = max(options, key=lambda r: r['k'] * (r[p] - cost * (1 - r[p])))
    return best if best[p] > cost * (1 - best[p]) else None


def outcome(rows, policy, cost=1.0):
    groups = {}
    for r in rows:
        groups.setdefault(r['id'], []).append(r)
    out = []
    for e, options in groups.items():
        shown = policy(options)
        out.append({'id': e, 'paper': options[0]['paper'], 'asked': options[0]['asked'], 'shown': float(bool(shown)),
                    'k': shown['k'] if shown else 0, 'good': shown['good'] if shown else 0.0,
                    'value': shown['k'] * (shown['good'] - cost * (1 - shown['good'])) if shown else 0.0})
    return out


def summary(out):
    n = sum(r['shown'] for r in out)
    return {'shown': n / len(out), 'acceptable_of_shown': sum(r['good'] for r in out) / n if n else None,
            'requests_helped': mean([r['good'] for r in out]), 'requests_misled': mean([r['shown'] - r['good'] for r in out]),
            'words_accepted_per_request': mean([r['k'] * r['good'] for r in out]), 'value_per_request': mean([r['value'] for r in out]),
            'lengths_shown': dict(sorted(Counter(r['k'] for r in out).items()))}


full = lambda r: r['k'] == r['asked']
choices = {c: cv_brier(c) for n in range(3) for c in combinations(SIGNALS, n)}
best = min(choices, key=choices.get)
report = {'dev_selection': sorted([['length', *c], v] for c, v in choices.items())}
report['chosen'] = ['length', *best]
for name, keys in {'p': best, 'p_length': ()}.items():
    f = fit_many([features(r, keys) for r in dev], good(dev))
    for r in test:
        r[name] = f(features(r, keys))
    for r in dev:  # out-of-fold, so dev results aren't flattered
        r[name] = r['cv_' + '+'.join(keys)]

for split, rows in data.items():
    out = report[split] = {'acceptable': {f'asked{a}_first{k}': mean(good([r for r in rows if r['asked'] == a and r['k'] == k]))
                                          for a in (10, 30, 60) for k in (10, 30, 60) if k <= a}}
    by = {(r['id'], r['k']): r for r in rows}
    out['relabel_agreement'] = [sum(r['old'] == r['good'] for r in rows if full(r)), 150]
    out['of_unacceptable_full_first10_acceptable'] = {a: [int(sum(by[r['id'], 10]['good'] for r in z)), len(z)]
                                                      for a in (30, 60) for z in [[r for r in rows if r['asked'] == a and full(r) and not r['good']]]}
    out['acceptable_full_but_not_first10'] = [sum(not by[r['id'], 10]['good'] for r in rows if r['asked'] > 10 and full(r) and r['good']),
                                              sum(r['asked'] > 10 and full(r) and r['good'] for r in rows)]
    out['first10_errors'] = dict(Counter(r['error'] for r in rows if r['k'] == 10 and r['error']).most_common())
    out['first10_minus_full_ci95'] = interval(rows, lambda s: mean(good([r for r in s if r['asked'] > 10 and r['k'] == 10])) - mean(good([r for r in s if r['asked'] > 10 and full(r)])))
    for name in ('p', 'p_length'):
        p = [r[name] for r in rows]
        order = sorted(rows, key=lambda r: r[name]); m = len(rows) // 5
        out['calibration_' + name] = {'brier': brier(p, good(rows)), 'ece5': ece(p, good(rows)), 'auroc': auroc(p, good(rows)),
            'auroc_first10': auroc([r[name] for r in rows if r['k'] == 10], good([r for r in rows if r['k'] == 10])),
            'reliability': [[mean([r[name] for r in order[i*m:i*m+m]]), mean(good(order[i*m:i*m+m]))] for i in range(5)]}
    out['brier_minus_length_ci95'] = interval(rows, lambda s: mean([(r['p'] - r['good']) ** 2 - (r['p_length'] - r['good']) ** 2 for r in s]))
    out['policies'] = {}
    for cost in (1.0, 0.5, 2.0):
        policies = {'always_full': lambda o: next(r for r in o if full(r)),
                    'always_first10': lambda o: next(r for r in o if r['k'] == 10),
                    'full_or_nothing': lambda o: decide(o, 'p', cost, full),
                    'first10_or_nothing': lambda o: decide(o, 'p', cost, lambda r: r['k'] == 10),
                    'adaptive_length_only': lambda o: decide(o, 'p_length', cost),
                    'adaptive': lambda o: decide(o, 'p', cost)}
        runs = {n: outcome(rows, f, cost) for n, f in policies.items()}
        part = out['policies'][f'cost{cost:g}'] = {n: summary(r) for n, r in runs.items()}
        for other in policies:
            if other != 'adaptive':
                ref = {r['id']: r for r in runs[other]}
                part[other]['adaptive_minus_this_ci95'] = {k: interval(
                    [{'paper': r['paper'], 'd': r[key] - ref[r['id']][key]} for r in runs['adaptive']], lambda s: mean([r['d'] for r in s]))
                    for k, key in (('value', 'value'), ('requests_helped', 'good'))}

if __name__ == '__main__':
    write_json(ROOT / 'results/ms4-cuts/cut-analysis.json', report)
    print(json.dumps(report, indent=1))
