"""Do our conclusions depend on which AI judge made the labels? (CPU)

Judges: Claude Opus 5.5 (main) and Claude Sonnet 5.5, each labeling the same 554 texts blind and without seeing the other.
Each conclusion is recomputed, with its calibration map refit on dev, under three label sets: opus, sonnet, and strict
(acceptable only if both say so). Agreement between two Claude models is not proof that either matches a human.

    python scripts/check_ms4_judges.py
"""
import csv
import json
from pathlib import Path
import subprocess
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT / 'scripts'), str(ROOT)]
OUT = ROOT / 'results/ms4-cuts'


def read(split, tag=''):
    with (OUT / f'{split}-labels{tag}.csv').open(encoding='utf-8-sig') as file:
        return {(r['example_id'], int(r['words'])): float(r['acceptable']) for r in csv.DictReader(file)}


def labels(split, judge):
    opus, sonnet = read(split), read(split, '-sonnet')
    assert opus.keys() == sonnet.keys()
    return {'opus': opus, 'sonnet': sonnet, 'strict': {k: opus[k] * sonnet[k] for k in opus}}[judge]


def conclusions(judge):
    """Run in a fresh process: the analysis modules compute on import."""
    import analyze_ms4_labels as base
    original = base.sheet
    lab = {s: labels(s, judge) for s in ('dev', 'test')}

    def sheet(name):  # full-length labels from this judge
        rows = original(name)
        if name in ('ai-dev-150.csv', 'ai-test-150.csv'):
            mine = lab[name.split('-')[1]]
            for e, r in rows.items():
                r['acceptable'] = str(int(mine[e, int(r['target_words'])]))
        return rows
    base.sheet = sheet
    import analyze_ms4_signals as signals
    import analyze_ms4_cuts as cuts
    from common import mean
    from explore_ms4_low_confidence import interval
    assert judge != 'opus' or all(r['good'] == lab[s][r['id'], r['k']] for s in lab for r in cuts.data[s])
    if judge != 'opus':  # redo the cut analysis with this judge's labels: same score, map refit on dev
        for s, rows in cuts.data.items():
            for r in rows:
                r['good'] = lab[s][r['id'], r['k']]
    chosen = ('numbers_supported', 'p_true_samples')
    for name, keys in (('p', chosen), ('p_length', ())):
        f = cuts.fit_many([cuts.features(r, keys) for r in cuts.dev], cuts.good(cuts.dev))
        for r in cuts.test:
            r[name] = f(cuts.features(r, keys))
    test = cuts.test
    runs = {n: cuts.outcome(test, f) for n, f in {
        'always_first10': lambda o: next(r for r in o if r['k'] == 10), 'full_or_nothing': lambda o: cuts.decide(o, 'p', 1, cuts.full),
        'calibrated_length': lambda o: cuts.decide(o, 'p')}.items()}
    gain = lambda other, key: interval([{'paper': a['paper'], 'd': a[key] - b[key]} for a, b in zip(runs['calibrated_length'], runs[other])],
                                       lambda s: mean([r['d'] for r in s]))
    high = [r for r in test if r['k'] == 10 and r['p'] > 0.7]
    rows = signals.data['test']
    decent = [r for r in rows if r['rougeL'] >= 0.2]
    value = lambda k: {**{x: signals.report['signals'][k]['with_length'][x] for x in ('test_auroc',)},
                       'gain_over_length_ci95': signals.report['signals'][k]['with_length_minus_length']['auroc_ci95']}
    return {
        'acceptable_test': {'full': mean([r['good'] for r in rows]),
                            **{f'asked{a}_first{k}': mean([r['good'] for r in test if r['asked'] == a and r['k'] == k])
                               for a in (10, 30, 60) for k in (10, 30, 60) if k <= a}},
        'decent_rouge_but_unacceptable': mean([1 - r['good'] for r in decent]),
        'length_auroc': signals.report['length']['test_auroc'],
        'signals_with_length': {k: value(k) for k in ('probability', 'entailment', 'consistency', 'p_true_samples_1.5b', 'p_true_7b', 'p_true_samples_7b')},
        'policies': {n: {x: v for x, v in cuts.summary(r).items() if x != 'words_accepted_per_request'} for n, r in runs.items()},
        'calibrated_minus_full_or_nothing_ci95': {k: gain('full_or_nothing', x) for k, x in (('value', 'value'), ('requests_helped', 'good'))},
        'calibrated_minus_first10_value_ci95': gain('always_first10', 'value'),
        'confident_over_0.7': {'n': len(high), 'predicted': mean([r['p'] for r in high]), 'acceptable': mean([r['good'] for r in high])}}


if __name__ == '__main__':
    if len(sys.argv) > 1:
        print('JSON' + json.dumps(conclusions(sys.argv[1])))
        raise SystemExit
    from analyze_ms4_labels import kappa
    from common import write_json
    report = {'agreement': {}}
    for s in ('dev', 'test'):
        a, b = labels(s, 'opus'), labels(s, 'sonnet')
        for k in ('all', 10, 30, 60):
            keys = [x for x in sorted(a) if k in ('all', x[1])]
            report['agreement'][f'{s}_{k}'] = {**kappa([a[x] for x in keys], [b[x] for x in keys]),
                'only_opus_accepts': sum(a[x] > b[x] for x in keys), 'only_sonnet_accepts': sum(a[x] < b[x] for x in keys)}
    for judge in ('opus', 'sonnet', 'strict'):
        done = subprocess.run([sys.executable, __file__, judge], capture_output=True, text=True)
        if done.returncode:
            raise SystemExit(done.stderr[-3000:])
        report[judge] = json.loads(done.stdout.split('JSON', 1)[1])
    write_json(OUT / 'judge-check.json', report)
    print(json.dumps(report, indent=1))
