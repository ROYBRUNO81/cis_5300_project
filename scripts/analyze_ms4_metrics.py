"""Which reference metric tracks what a writer would accept? (CPU, stdlib)

Inputs: results/ms4-metrics/{split}-metric-scores.jsonl from scripts/ms4_metric_scores.py, and the blind AI labels in
results/ms4-cuts (Claude Opus 5.5 = main, Claude Sonnet 5.5 = second judge, strict = both accept).

Fixed before looking at any result:
  * The main measure is AUROC *within the same shown length*: over pairs of one acceptable and one unacceptable text with
    the same number of words, how often the metric scores the acceptable one higher. Pooling lengths would reward a
    metric for simply liking short texts, and length already predicts acceptability (Objective A).
  * Main comparison: each metric against ROUGE-L, on test, Opus labels, with paper-bootstrap 95% intervals.
  * Grace's question (does the metric penalize vague or wrong details?) is answered per error type, on dev and test
    pooled because some error types are rare.
  * One learned metric: logistic regression on the four metrics plus shown length, fit on dev, scored on test once.

    python scripts/analyze_ms4_metrics.py
"""
import csv
import json
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT / 'scripts'), str(ROOT)]
from analyze_ms4_labels import fit_many
from common import mean, write_json
from explore_ms4_low_confidence import interval

OUT = ROOT / 'results/ms4-metrics'
METRICS = ['rougeL_f1', 'bertscore_f1', 'bleurt', 'detail_f1', 'alignscore_ref', 'alignscore_src']
LEARNED = ['rougeL_f1', 'bertscore_f1', 'bleurt', 'detail_f1']  # the learned mix was fixed before AlignScore was added
NAMES = {'rougeL_f1': 'ROUGE-L', 'bertscore_f1': 'BERTScore', 'bleurt': 'BLEURT', 'detail_f1': 'Key-detail F1', 'alignscore_ref': 'AlignScore vs author', 'alignscore_src': 'AlignScore vs source (no answer)', 'learned': 'Learned (4 metrics + length)'}
JUDGES = ('opus', 'sonnet', 'gpt', 'strict', 'majority')


def labels(split, tag=''):
    with (ROOT / f'results/ms4-cuts/{split}-labels{tag}.csv').open(encoding='utf-8-sig') as f:
        return {(r['example_id'], int(r['words'])): r for r in csv.DictReader(f)}


def load(split):
    opus, sonnet, gpt = labels(split), labels(split, '-sonnet'), labels(split, '-gpt')
    align = {(a['example_id'], a['words']): a for a in map(json.loads, (OUT / f'{split}-alignscore.jsonl').read_text(encoding='utf-8').splitlines())}
    rows = []
    for r in map(json.loads, (OUT / f'{split}-metric-scores.jsonl').read_text(encoding='utf-8').splitlines()):
        key = (r['example_id'], r['words'])
        o, s, g = float(opus[key]['acceptable']), float(sonnet[key]['acceptable']), float(gpt[key]['acceptable'])
        rows.append(r | {'paper': r['paper_id'], 'opus': o, 'sonnet': s, 'gpt': g, 'strict': o * s, 'majority': float(o + s + g >= 2),
                         'error': opus[key]['error_type'] or None, 'full': r['words'] == r['asked'],
                         'alignscore_ref': align[key]['alignscore_ref'], 'alignscore_src': align[key]['alignscore_src']})
    return rows


def auroc_within(rows, metric, judge):
    """Pairs of one acceptable and one unacceptable text of the same shown length; ties count half."""
    wins = pairs = 0.0
    for k in {r['words'] for r in rows}:
        pos = [r[metric] for r in rows if r['words'] == k and r[judge] and r[metric] is not None]
        neg = [r[metric] for r in rows if r['words'] == k and not r[judge] and r[metric] is not None]
        wins += sum((p > n) + 0.5 * (p == n) for p in pos for n in neg)
        pairs += len(pos) * len(neg)
    return wins / pairs if pairs else float('nan')


def auroc_types(rows, metric, error):
    """Acceptable text vs a text with this error type, same shown length (Opus labels)."""
    wins = pairs = 0.0
    for k in {r['words'] for r in rows}:
        pos = [r[metric] for r in rows if r['words'] == k and r['opus'] and r[metric] is not None]
        neg = [r[metric] for r in rows if r['words'] == k and r['error'] == error and r[metric] is not None]
        wins += sum((p > n) + 0.5 * (p == n) for p in pos for n in neg)
        pairs += len(pos) * len(neg)
    return (wins / pairs if pairs else None), sum(1 for r in rows if r['error'] == error and r[metric] is not None)


def table(rows, judge, ci=False):  # intervals for the main judge and the other company's judge
    out = {}
    for m in METRICS + (['learned'] if 'learned' in rows[0] else []):
        out[m] = {'auroc_same_length': auroc_within(rows, m, judge), 'n': sum(r[m] is not None for r in rows)}
        if ci and m != 'rougeL_f1' and judge in ('opus', 'gpt'):
            # detail F1 is undefined for some texts: compare both metrics on the texts where it is defined
            out[m]['minus_rougeL_ci95'] = interval(rows, lambda s, m=m: auroc_within([r for r in s if r[m] is not None], m, judge)
                                                   - auroc_within([r for r in s if r[m] is not None], 'rougeL_f1', judge))
        if m == 'detail_f1':
            out[m]['rougeL_on_same_texts'] = auroc_within([r for r in rows if r[m] is not None], 'rougeL_f1', judge)
    return out


def fooled(rows, metric, judge='opus', top=0.3):
    """Among the texts a metric ranks in its top 30% (within each length), the share the judge rejects."""
    picked = []
    for k in {r['words'] for r in rows}:
        group = sorted([r for r in rows if r['words'] == k and r[metric] is not None], key=lambda r: -r[metric])
        picked += group[:round(top * len(group))]
    return {'unacceptable_share': mean([1 - r[judge] for r in picked]), 'n': len(picked)}


def features(r):
    return [r['rougeL_f1'], r['bertscore_f1'], r['bleurt'], r['detail_f1'] if r['detail_f1'] is not None else 0.0,
            float(r['detail_f1'] is not None), float(r['words'] == 30), float(r['words'] == 60)]


def main():
    data = {s: load(s) for s in ('dev', 'test')}
    f = fit_many([features(r) for r in data['dev']], [r['opus'] for r in data['dev']])
    for s, rows in data.items():
        for r in rows:
            r['learned'] = f(features(r))  # dev values are in-sample; only test is a fair check
    report = {'n_texts': {s: len(v) for s, v in data.items()},
              'share_with_reference_details': {s: mean([r['detail_f1'] is not None for r in v]) for s, v in data.items()},
              'acceptable_rate': {s: {j: mean([r[j] for r in v]) for j in JUDGES} for s, v in data.items()},
              'sanity': json.loads((OUT / 'sanity.json').read_text()) | json.loads((OUT / 'alignscore-sanity.json').read_text())}
    test, dev = data['test'], data['dev']
    full = lambda rows: [r for r in rows if r['full']]
    ten = lambda rows: [r for r in rows if r['words'] == 10]
    report['test_all_texts'] = {j: table(test, j, ci=True) for j in JUDGES}
    report['test_full_suggestions'] = {j: table(full(test), j, ci=True) for j in JUDGES}
    report['test_10_words'] = {j: table(ten(test), j) for j in JUDGES}
    report['dev_all_texts'] = {j: table(dev, j) for j in JUDGES}
    both = dev + test
    errors = ['generic', 'invented', 'wrong_claim', 'repetition', 'off_topic', 'copied']
    report['error_types_dev_and_test'] = {m: {e: auroc_types(both, m, e) for e in errors} for m in METRICS + ['learned']}
    report['error_types_test'] = {m: {e: auroc_types(test, m, e) for e in errors} for m in METRICS + ['learned']}
    report['error_counts_dev_and_test'] = {e: sum(r['error'] == e for r in both) for e in errors}
    group = lambda g: [r for r in both if (r['opus'] if g == 'acceptable' else r['error'] == g)]
    report['mean_by_label_dev_and_test'] = {m: {g: mean([r[m] for r in group(g) if r[m] is not None]) for g in ['acceptable'] + errors} for m in METRICS}
    report['test_top30_unacceptable'] = {m: fooled(full(test), m) for m in METRICS + ['learned']}
    report['test_top30_unacceptable_all_texts'] = {m: fooled(test, m) for m in METRICS + ['learned']}
    # The example from the plan: one wrong grant number at ROUGE-L 0.70
    grant = [r for r in test if '62073202' in r['shown'] and r['full']]
    report['grant_number_example'] = [{k: r[k] for k in ('example_id', 'words', 'shown', 'reference', 'rougeL_f1', 'bertscore_f1', 'bleurt', 'detail_f1', 'alignscore_ref', 'alignscore_src', 'opus', 'gpt')} for r in grant]
    # Percentile of that example among the test texts of the same length, per metric
    for g in report['grant_number_example']:
        same = [r for r in test if r['words'] == g['words']]
        g['percentile'] = {m: mean([r[m] <= g[m] for r in same if r[m] is not None]) for m in METRICS if g[m] is not None}
    # Reference-free comparison: Hans's confidence scores (no access to the author's text) on the same full test suggestions
    predict = json.loads((ROOT / 'results/ms4-trained/predictions.json').read_text())
    with (ROOT / 'results/ms4-labels/ai-test-150.csv').open(encoding='utf-8-sig') as f:
        order = [r['example_id'] for r in csv.DictReader(f)]
    rows = full(test)
    for name in ('probe_14b_3582_recalibrated', 'length+p_true_7b'):
        value = dict(zip(order, predict[name]['test']))
        for r in rows:
            r[name] = value[r['example_id']]
    report['test_full_reference_free'] = {name: {j: auroc_within(rows, name, j) for j in JUDGES} for name in ('probe_14b_3582_recalibrated', 'length+p_true_7b')}
    report['test_full_probe_minus_rougeL_ci95'] = interval(rows, lambda s: auroc_within(s, 'probe_14b_3582_recalibrated', 'opus') - auroc_within(s, 'rougeL_f1', 'opus'))
    write_json(OUT / 'metric-analysis.json', report)
    print('Reference-free on test full (same length):', report['test_full_reference_free'], report['test_full_probe_minus_rougeL_ci95'])
    print('detail rows', {j: (report['test_full_suggestions'][j]['detail_f1']['n'], round(report['test_full_suggestions'][j]['detail_f1']['rougeL_on_same_texts'],3)) for j in JUDGES})
    print('all texts detail', {j: (report['test_all_texts'][j]['detail_f1']['n'], round(report['test_all_texts'][j]['detail_f1']['rougeL_on_same_texts'],3)) for j in JUDGES})
    print('means', json.dumps(report['mean_by_label_dev_and_test'], indent=0))
    print('full CIs', {NAMES[m]: [round(x, 3) for x in v['minus_rougeL_ci95']] for m, v in report['test_full_suggestions']['opus'].items() if 'minus_rougeL_ci95' in v})
    print('dev all', {j: {NAMES[m]: round(v['auroc_same_length'], 3) for m, v in report['dev_all_texts'][j].items()} for j in JUDGES})
    print('10w', {j: {NAMES[m]: round(v['auroc_same_length'], 3) for m, v in report['test_10_words'][j].items()} for j in JUDGES})
    print('top30 all', report['test_top30_unacceptable_all_texts'], report['share_with_reference_details'], report['acceptable_rate'])

    print('Test, all labeled texts (full + cuts), AUROC within same length')
    for j in JUDGES:
        print(' ', j, {NAMES[m]: round(v['auroc_same_length'], 3) for m, v in report['test_all_texts'][j].items()})
    print('  CI vs ROUGE-L (opus):', {NAMES[m]: [round(x, 3) for x in v['minus_rougeL_ci95']] for m, v in report['test_all_texts']['opus'].items() if 'minus_rougeL_ci95' in v})
    print('Test, full suggestions only')
    for j in JUDGES:
        print(' ', j, {NAMES[m]: round(v['auroc_same_length'], 3) for m, v in report['test_full_suggestions'][j].items()})
    print('Error types, dev+test (acceptable vs type, same length):', report['error_counts_dev_and_test'])
    for m, v in report['error_types_dev_and_test'].items():
        print(' ', NAMES[m], {e: round(a, 2) for e, (a, n) in v.items()})
    print('Top 30% by metric, share unacceptable (test full):', {NAMES[m]: round(v['unacceptable_share'], 2) for m, v in report['test_top30_unacceptable'].items()})
    print('Grant example:', json.dumps(report['grant_number_example'], indent=1))


if __name__ == '__main__':
    main()
