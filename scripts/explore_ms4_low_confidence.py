"""First-pass analysis of low-confidence suggestions from the final system (CPU, stdlib).

Confidence is sampling consistency. Low / high = bottom / top 30% within each target length,
so the groups have the same length mix. Asks three things of saved outputs:
  metric   - does low confidence still go with low quality under BERTScore?
  context  - are the author's words available in the prefix, passage or earlier paragraphs?
  calibration - does a logistic map from consistency to P(good), fit on dev, hold on test?

    python scripts/explore_ms4_low_confidence.py
"""
from collections import defaultdict
import json
import math
from pathlib import Path
import random
import re
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from common import mean, read_jsonl, write_json

STOP = set('''a an the of in on at to for from by with and or but if then than that this these those is are was were be
been being as it its we our they their he she his her you your i not no do does did can could may might will would should
which who whom whose what when where how there here also such into over under between each both more most other some any
all have has had using used use via per et al'''.split())


def words(text):
    return {w for w in re.findall(r'[a-z][a-z0-9-]+|\d+(?:\.\d+)?', text.lower()) if w not in STOP}


def share(target, source):
    t = words(target)
    return len(t & source) / len(t) if t else float('nan')


def load(path):
    return {r['example_id']: r for r in read_jsonl(ROOT / path)}


def interval(rows, statistic, iterations=2000):
    papers = defaultdict(list)
    for r in rows:
        papers[r['paper']].append(r)
    keys, rng, draws = sorted(papers), random.Random(5300), []
    for _ in range(iterations):
        value = statistic([r for _ in keys for r in papers[rng.choice(keys)]])
        if value == value:
            draws.append(value)
    draws.sort()
    return [draws[int(0.025 * len(draws))], draws[int(0.975 * len(draws)) - 1]]


def average(rows, key):
    return mean([r[key] for r in rows if r[key] == r[key]]) if rows else float('nan')


def spearman(x, y):
    def rank(v):
        order = sorted(range(len(v)), key=lambda i: v[i])
        out, i = [0.0] * len(v), 0
        while i < len(v):
            j = i
            while j + 1 < len(v) and v[order[j + 1]] == v[order[i]]:
                j += 1
            for k in range(i, j + 1):
                out[order[k]] = (i + j) / 2
            i = j + 1
        return out
    a, b = rank(x), rank(y)
    ma, mb = mean(a), mean(b)
    denominator = math.sqrt(sum((p - ma) ** 2 for p in a) * sum((q - mb) ** 2 for q in b))
    return sum((p - ma) * (q - mb) for p, q in zip(a, b)) / denominator


def fit(x, y):
    """One-feature logistic regression by Newton's method with a tiny ridge."""
    m = mean(x); s = math.sqrt(mean([(v - m) ** 2 for v in x])); a = b = 0.0
    for _ in range(50):
        g0 = g1 = h00 = h01 = 0.0; h11 = 1e-6
        for v, t in zip(x, y):
            z = (v - m) / s; p = 1 / (1 + math.exp(-(a + b * z))); w = p * (1 - p)
            g0 += t - p; g1 += (t - p) * z; h00 += w; h01 += w * z; h11 += w * z * z
        d = h00 * h11 - h01 * h01
        a += (h11 * g0 - h01 * g1) / d; b += (h00 * g1 - h01 * g0) / d
    return lambda v: 1 / (1 + math.exp(-(a + b * (v - m) / s)))


def brier(p, y):
    return mean([(a - b) ** 2 for a, b in zip(p, y)])


def ece(p, y, bins=5):
    """Equal-count bins, because 150 examples leave fixed-width bins nearly empty."""
    order = sorted(range(len(p)), key=lambda i: p[i]); total = 0.0
    for k in range(bins):
        idx = order[k * len(p) // bins:(k + 1) * len(p) // bins]
        total += len(idx) / len(p) * abs(mean([p[i] for i in idx]) - mean([y[i] for i in idx]))
    return total


def rows_for(split):
    gold = load(f'data/processed/{split}.jsonl')
    base = f'results/ms4/{split}-ft-prefix-epoch-1-bm25'
    scores, predictions = load(base + '-scores.jsonl'), load(base + '-predictions.jsonl')
    prefix_only = load({'dev': 'results/ms3-utility/dev-prefix-scores.jsonl',
                        'test': 'results/strong-test-scores.jsonl'}[split])
    frozen = load({'dev': 'results/ms3-utility/dev-bm25-scores.jsonl',
                   'test': 'results/ms3/test-bm25-default-scores.jsonl'}[split])
    agreement = load(f'results/ms4-lowconf/{split}-mbr-predictions.jsonl')
    passages = load({'dev': 'results/ms3-generator-7b/bm25-inputs.json',
                     'test': 'results/ms3/test-bm25-default-passages.jsonl'}[split]) if split == 'test' else \
        {r['example_id']: r for r in json.loads((ROOT / 'results/ms3-generator-7b/bm25-inputs.json').read_text())}
    rows = []
    for e, g in gold.items():
        earlier = {c['paragraph_index']: c['text'] for c in g['context']}
        passage = words(' '.join(earlier[p['paragraph_index']] for p in passages[e]['retrieved']))
        prefix, whole = words(g['prefix']), words(' '.join(earlier.values()))
        rows.append({
            'id': e, 'paper': g['paper_id'], 'length': g['target_words'],
            'consistency': agreement[e]['consistency'], 'probability': predictions[e]['confidence'],
            'rougeL': scores[e]['rougeL_f1'], 'bertscore': scores[e]['bertscore_f1'],
            'bm25_gain': frozen[e]['rougeL_f1'] - prefix_only[e]['rougeL_f1'],
            'bm25_score': passages[e]['retrieved'][0]['score'],
            'in_prefix': share(g['target'], prefix), 'in_passage': share(g['target'], passage),
            'in_prefix_or_passage': share(g['target'], prefix | passage),
            'in_any_earlier_text': share(g['target'], prefix | whole),
            'elsewhere_not_retrieved': share(g['target'], prefix | whole) - share(g['target'], prefix | passage),
            'prefix_words': len(g['prefix'].split()),
            'target_has_number': float(bool(re.search(r'\d', g['target']))),
            'target_has_citation': float(bool(re.search(r'\[\d|\(\w[^()]*\d{4}|et al', g['target']))),
            'section_intro': float('intro' in (g.get('section') or '').lower())})
    for n in (10, 30, 60):
        group = sorted([r for r in rows if r['length'] == n], key=lambda r: r['consistency'])
        k = int(0.3 * len(group))
        for i, r in enumerate(group):
            r['group'] = 'low' if i < k else 'high' if i >= len(group) - k else 'middle'
    return rows


KEYS = ['rougeL', 'bertscore', 'bm25_gain', 'bm25_score', 'in_prefix', 'in_passage', 'in_prefix_or_passage',
        'in_any_earlier_text', 'elsewhere_not_retrieved', 'prefix_words', 'target_has_number', 'target_has_citation', 'section_intro']
data, report = {s: rows_for(s) for s in ('dev', 'test')}, {}


def main():
    for split, rows in data.items():
        low, high = ([r for r in rows if r['group'] == g] for g in ('low', 'high'))
        out = report[split] = {'n_low': len(low), 'n_high': len(high), 'groups': {}}
        for key in KEYS:
            out['groups'][key] = {
                'low': average(low, key), 'high': average(high, key),
                'high_minus_low_ci95': interval(rows, lambda s: average([r for r in s if r['group'] == 'high'], key)
                                                - average([r for r in s if r['group'] == 'low'], key))}
        out['spearman_consistency'] = {k: spearman([r['consistency'] for r in rows], [r[k] for r in rows])
                                       for k in ('rougeL', 'bertscore')}
        median_bert = sorted(r['bertscore'] for r in rows)[len(rows) // 2]
        out['low_confidence_low_rouge_high_bertscore'] = [
            sum(r['rougeL'] < 0.2 and r['bertscore'] >= median_bert for r in low), sum(r['rougeL'] < 0.2 for r in low)]

    good = {s: [float(r['rougeL'] >= 0.2) for r in rows] for s, rows in data.items()}
    report['calibration_test'] = {}
    for signal in ('probability', 'consistency'):
        x = {s: [r[signal] for r in rows] for s, rows in data.items()}
        calibrate = fit(x['dev'], good['dev']); p = [calibrate(v) for v in x['test']]
        report['calibration_test'][signal] = {
            'raw_brier': brier(x['test'], good['test']), 'raw_ece5': ece(x['test'], good['test']),
            'calibrated_brier': brier(p, good['test']), 'calibrated_ece5': ece(p, good['test'])}
    rate = mean(good['dev'])
    report['calibration_test']['constant_dev_rate'] = {'calibrated_brier': brier([rate] * 150, good['test'])}
    write_json(ROOT / 'results/ms4-lowconf/low-confidence-exploration.json', report)
    for s in ('dev', 'test'):
        print(s, {k: v for k, v in report[s].items() if k != 'groups'})
        for k, v in report[s]['groups'].items():
            print(f"  {k:26} low {v['low']:8.3f} high {v['high']:8.3f}  diff CI [{v['high_minus_low_ci95'][0]:+.3f}, {v['high_minus_low_ci95'][1]:+.3f}]")
    print(json.dumps(report['calibration_test'], indent=1))


if __name__ == '__main__':
    main()
