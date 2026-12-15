"""Extension 5, continued: does the trained 14B probe hold with a second judge, and does it improve what we show? (CPU)

Fixed before running:
  - Probe: the one chosen in analyze_ms4_trained.py (14B, 3,582 train labels). It is applied to the 10- and 30-word cuts as well, with the shown length.
  - Recalibrated on all dev texts (full and cut), like the Objective C score. Same decision rule: show the length with the highest k * (2p - 1) if positive.
  - Compared with the Objective C score (length + numbers supported + P(True) 7B with samples) and with showing everything or 10 words.
  - Each result is computed with Opus labels, Sonnet labels, and strict labels (both must accept). Only the recalibration and the reference score
    are refit; the probe itself is always trained on Opus labels. Test examples had been used many times before.

    python scripts/analyze_ms4_trained_policy.py
"""
import json
from pathlib import Path
import sys

import numpy as np
from sklearn.linear_model import LogisticRegression

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT / 'scripts'), str(ROOT)]
import analyze_ms4_cuts as cuts
import analyze_ms4_trained as trained
from analyze_ms4_labels import auroc, fit_many
from check_ms4_judges import labels
from common import mean, write_json
from explore_ms4_low_confidence import brier, ece, interval

FOLDER, REFERENCE = trained.FOLDER, ('numbers_supported', 'p_true_samples')
logit = lambda p: np.log(np.clip(p, 1e-6, 1 - 1e-6) / (1 - np.clip(p, 1e-6, 1 - 1e-6)))


def main():
    setting = json.loads((FOLDER / 'trained-analysis.json').read_text())
    assert setting['chosen_on_dev'] == 'probe_14b_3582_recalibrated'
    chosen = setting['candidates']['probe_14b_setting']
    states = {s: trained.hidden(s, '14b') for s in ('train', 'train-extra', 'dev', 'test')}
    j = [int(v) for v in states['train'][1]].index(chosen['layer'])
    vector = lambda table, e, k: np.concatenate([table[e][j], [float(k == 30), float(k == 60)]]).astype(np.float64)
    x, y = [], []
    for s in ('train', 'train-extra'):
        for r in trained.rows(s):
            x.append(vector(states[s][0], r['id'], r['length'])); y.append(r['good'])
    probe = trained.logistic(x, y, chosen['C'])
    for s, rows in cuts.data.items():
        table = {None: states[s][0]}
        for k in (10, 30):
            z = np.load(FOLDER / f'{s}-hidden-14b-cut{k}.npz'); values = z['states']
            table[k] = {e: values[i] for i, e in enumerate(z['ids'])}
        raw = probe.predict_proba(np.array([vector(table[None if r['k'] == r['asked'] else r['k']], r['id'], r['k']) for r in rows]))[:, 1]
        for r, p in zip(rows, raw):
            r['raw'] = float(p)
    report = {}
    for judge in ('opus', 'sonnet', 'strict'):
        for s, rows in cuts.data.items():
            lab = labels(s, judge)
            for r in rows:
                r['good'] = lab[r['id'], r['k']]
        dev, test = cuts.dev, cuts.test
        recal = LogisticRegression().fit(logit(np.array([r['raw'] for r in dev])).reshape(-1, 1), [r['good'] for r in dev])
        old, length = (fit_many([cuts.features(r, k) for r in dev], cuts.good(dev)) for k in (REFERENCE, ()))
        for r, p in zip(test, recal.predict_proba(logit(np.array([r['raw'] for r in test])).reshape(-1, 1))[:, 1]):
            r['new'], r['old'], r['len'] = float(p), old(cuts.features(r, REFERENCE)), length(cuts.features(r, ()))
        out = report[judge] = {'scores': {}}
        for name, group in {'all_texts': test, 'full_length': [r for r in test if r['k'] == r['asked']], 'first10': [r for r in test if r['k'] == 10]}.items():
            out['scores'][name] = {k: {'auroc': auroc([r[k] for r in group], cuts.good(group)), 'brier': brier([r[k] for r in group], cuts.good(group)),
                                       'ece5': ece([r[k] for r in group], cuts.good(group))} for k in ('len', 'old', 'new')}
            out['scores'][name]['new_minus_old_ci95'] = {
                'auroc': interval(group, lambda s: auroc([r['new'] for r in s], cuts.good(s)) - auroc([r['old'] for r in s], cuts.good(s))),
                'brier': interval(group, lambda s: mean([(r['new'] - r['good']) ** 2 - (r['old'] - r['good']) ** 2 for r in s]))}
        out['confident_over_0.7'] = {k: {'n': len(h), 'predicted': mean([r[k] for r in h]), 'acceptable': mean(cuts.good(h))}
                                     for k in ('old', 'new') for h in [[r for r in test if r['k'] == 10 and r[k] > 0.7]]}
        for cost in (1, 2):
            runs = {n: cuts.outcome(test, f, cost) for n, f in {
                'always_full': lambda o: next(r for r in o if cuts.full(r)), 'always_first10': lambda o: next(r for r in o if r['k'] == 10),
                'old_full_or_nothing': lambda o: cuts.decide(o, 'old', cost, cuts.full), 'old_calibrated_length': lambda o: cuts.decide(o, 'old', cost),
                'new_full_or_nothing': lambda o: cuts.decide(o, 'new', cost, cuts.full), 'new_calibrated_length': lambda o: cuts.decide(o, 'new', cost)}.items()}
            part = out[f'policies_cost{cost}'] = {n: cuts.summary(r) for n, r in runs.items()}
            for other in runs:
                if other != 'new_calibrated_length':
                    ref = {r['id']: r for r in runs[other]}
                    part[other]['new_minus_this_ci95'] = {k: interval([{'paper': r['paper'], 'd': r[k] - ref[r['id']][k]} for r in runs['new_calibrated_length']],
                                                                      lambda s: mean([r['d'] for r in s])) for k in ('value', 'good')}
    write_json(FOLDER / 'policy-analysis.json', report)
    print(json.dumps(report))


if __name__ == '__main__':
    main()
