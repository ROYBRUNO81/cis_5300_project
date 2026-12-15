"""Extension 5: a bigger evaluator and a trained evaluator, following Kadavath et al. (2022) (CPU).

Diagnosis that led here: knowing exactly when the source contains the answer would not beat length + P(True) 7B (test AUROC 0.757 vs 0.795),
and most confident mistakes are wrong claims about content that is available. So the evaluator fails to check claims. Kadavath et al.
improve this with (1) bigger evaluators and (2) training on labeled examples (their P(IK) value head and fine-tuned P(True)). We had only 150 dev labels;
the AI judge now labels 1,182 train suggestions (frozen MS3 system, 237 papers that share none with dev or test).

Fixed before any result:
  Candidates: length + P(True) for each evaluator size (1.5B, 7B, 14B, 32B), fit on dev as before; length + P(True) fit on train;
  and a probe: L2 logistic regression on the evaluator's hidden state at the answer position, plus length, trained on train only.
  The probe's layer and strength are chosen by grouped cross-validation on train papers.
  The final score is the candidate with the lowest dev Brier; it is scored on test once, against length + P(True) 7B (our current best) and length.
  Intervals resample papers.

Round 2, added after round 1 showed the probe ranks best but is miscalibrated (trained at a 21% base rate; our system is at 33%):
  each probe is recalibrated on dev (logistic on its logit). Dev scores for recalibrated scores are out-of-fold over dev papers.
  The same lowest-dev-Brier rule then picks among all candidates. Round 1's test numbers for the uncalibrated probe were already seen.

Round 3, added because the learning curve was still rising: the same probes trained on 2,400 more labeled train-paper suggestions
  (3,582 in total), with the round 1 settings, recalibrated on dev. P(True) 14B's raw test AUROC (0.668) was seen before this round.
  The 32B was dropped: its download was too slow.

    python scripts/analyze_ms4_trained.py
"""
import csv
import json
from pathlib import Path
import sys

import numpy as np
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import GroupKFold
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT / 'scripts'), str(ROOT)]
from analyze_ms4_labels import auroc
from common import mean, read_jsonl, write_json
from explore_ms4_low_confidence import brier, ece, interval

FOLDER = ROOT / 'results/ms4-trained'
SIZES = {'1.5b': 'results/ms4-signals/{s}-self-eval-1.5b.jsonl', '7b': 'results/ms4-trained/{s}-self-eval-7b-h.jsonl',
         '14b': 'results/ms4-trained/{s}-self-eval-14b.jsonl', '32b': 'results/ms4-trained/{s}-self-eval-32b.jsonl'}


def sheet(split):
    name = {'train': 'ai-train-1182.csv', 'train-extra': 'ai-train-extra-2400.csv'}.get(split, f'ai-{split}-150.csv')
    with (ROOT / 'results/ms4-labels' / name).open(encoding='utf-8-sig') as file:
        return {r['example_id']: r for r in csv.DictReader(file)}


def rows(split):
    out = []
    for e, r in sheet(split).items():
        out.append({'id': e, 'paper': e.rsplit(':', 1)[0], 'length': int(r['target_words']), 'good': float(r['acceptable']) if r['acceptable'] else None})
    for size, path in SIZES.items():
        path = ROOT / path.format(s=split)
        if path.exists():
            values = {x['example_id']: x for x in read_jsonl(path)}
            for r in out:
                r['p_true_' + size] = values[r['id']]['p_true']
    return out


def onehot(r):
    return [float(r['length'] == 30), float(r['length'] == 60)]


def logistic(x, y, c=1.0):
    return make_pipeline(StandardScaler(), LogisticRegression(C=c, max_iter=5000)).fit(np.array(x), np.array(y))


def scores(rows, p):
    y = [r['good'] for r in rows]
    return {'auroc': auroc(p, y), 'brier': brier(p, y), 'ece5': ece(p, y),
            'top30_acceptable': mean([r['good'] for _, r in sorted(zip(p, rows), key=lambda t: -t[0])[:round(0.3 * len(rows))]])}


def hidden(split, size):
    path = FOLDER / f"{split}-hidden-{'7b-h' if size == '7b' else size}.npz"
    if not path.exists():
        return None
    z = np.load(path)
    states = z['states']  # read once: each z[...] access decompresses the whole array again
    return {e: states[i] for i, e in enumerate(z['ids'])}, list(z['layers'])


def main():
    data = {s: rows(s) for s in ('train', 'dev', 'test')}
    train, dev, test = data['train'], data['dev'], data['test']
    report = {'acceptable_rate': {s: mean([r['good'] for r in v]) for s, v in data.items()}, 'candidates': {}}
    predict = {}  # name -> {split: probabilities}

    def add(name, features, fit_on):
        model = logistic([features(r) for r in fit_on], [r['good'] for r in fit_on])
        predict[name] = {s: list(model.predict_proba(np.array([features(r) for r in data[s]]))[:, 1]) for s in ('dev', 'test')}

    add('length', onehot, dev)
    for size in SIZES:
        if all('p_true_' + size in data[s][0] for s in ('dev', 'test')):
            add(f'length+p_true_{size}', lambda r, k='p_true_' + size: onehot(r) + [r[k]], dev)
            report['candidates'][f'p_true_{size}_raw_auroc'] = {s: auroc([r['p_true_' + size] for r in data[s]], [r['good'] for r in data[s]]) for s in ('train', 'dev', 'test') if 'p_true_' + size in data[s][0]}
        if 'p_true_' + size in train[0]:
            add(f'length+p_true_{size}_fit_on_train', lambda r, k='p_true_' + size: onehot(r) + [r[k]], train)
    for size in ('7b', '14b', '32b'):
        states = {s: hidden(s, size) for s in data}
        if any(v is None for v in states.values()):
            continue
        layers = states['train'][1]
        matrix = {(s, j): np.array([np.concatenate([states[s][0][r['id']][j], onehot(r)]) for r in data[s]], dtype=np.float64)
                  for s in data for j in range(len(layers))}
        x = lambda s, j: matrix[s, j]
        y, groups = np.array([r['good'] for r in train]), [r['paper'] for r in train]
        best = None
        for j, layer in enumerate(layers):
            for c in (0.001, 0.01, 0.1):
                out = np.zeros(len(train))
                for a, b in GroupKFold(5).split(x('train', j), y, groups):
                    out[b] = logistic(x('train', j)[a], y[a], c).predict_proba(x('train', j)[b])[:, 1]
                value = float(np.mean((out - y) ** 2))
                print(size, layer, c, round(value, 4), file=sys.stderr, flush=True)
                if best is None or value < best[0]:
                    best = (value, j, int(layer), c)
        _, j, layer, c = best
        model = logistic(x('train', j), y, c)
        name = f'probe_{size}'
        # exploratory, dev only: does the probe need all 1,182 labels? (whole papers, 5 random draws per size)
        papers = sorted(set(groups)); curve = {}
        for frac in (0.125, 0.25, 0.5, 1.0):
            values = []
            for seed in range(5 if frac < 1 else 1):
                keep = set(np.random.RandomState(seed).permutation(papers)[:max(2, round(frac * len(papers)))])
                use = np.array([g in keep for g in groups])
                p = logistic(x('train', j)[use], y[use], c).predict_proba(x('dev', j))[:, 1]
                values.append(auroc(list(p), [r['good'] for r in dev]))
            curve[f'{int(use.sum()) if frac == 1 else round(frac * len(train))}'] = mean(values)
        report['candidates'][f'probe_{size}_dev_auroc_by_train_labels'] = curve
        predict[name] = {s: list(model.predict_proba(x(s, j))[:, 1]) for s in ('dev', 'test')}
        extra = hidden('train-extra', size)
        labeled = [r for r in rows('train-extra') if r['good'] is not None] if extra else []
        if labeled:
            more = np.array([np.concatenate([extra[0][r['id']][j], onehot(r)]) for r in labeled], dtype=np.float64)
            bigger = logistic(np.vstack([x('train', j), more]), np.concatenate([y, [r['good'] for r in labeled]]), c)
            predict[f'probe_{size}_3582'] = {s: list(bigger.predict_proba(x(s, j))[:, 1]) for s in ('dev', 'test')}
        report['candidates'][name + '_setting'] = {'layer': layer, 'C': c, 'train_cv_brier': best[0]}
    logit = lambda p: np.log(np.clip(p, 1e-6, 1 - 1e-6) / (1 - np.clip(p, 1e-6, 1 - 1e-6)))
    for name in [n for n in predict if n.startswith('probe_')]:
        z = {s: logit(np.array(predict[name][s])).reshape(-1, 1) for s in ('dev', 'test')}
        y_dev, groups = np.array([r['good'] for r in dev]), [r['paper'] for r in dev]
        oof = np.zeros(len(dev))
        for a, b in GroupKFold(5).split(z['dev'], y_dev, groups):
            oof[b] = LogisticRegression().fit(z['dev'][a], y_dev[a]).predict_proba(z['dev'][b])[:, 1]
        predict[name + '_recalibrated'] = {'dev': list(oof), 'test': list(LogisticRegression().fit(z['dev'], y_dev).predict_proba(z['test'])[:, 1])}
    report['dev'] = {n: scores(dev, p['dev']) for n, p in predict.items()}
    chosen = min((n for n in predict if n != 'length'), key=lambda n: report['dev'][n]['brier'])
    report['chosen_on_dev'] = chosen
    gold = {r['example_id']: r['domain'] for s in ('dev', 'test') for r in read_jsonl(ROOT / f'data/processed/{s}.jsonl')}
    report['by_domain_auroc'] = {s: {n: {d: auroc([p for p, r in zip(predict[n][s], data[s]) if gold[r['id']] == d], [r['good'] for r in data[s] if gold[r['id']] == d])
                                        for d in ('nlp', 'ml', 'cv')} for n in predict} for s in ('dev', 'test')}
    report['test'] = {n: scores(test, p['test']) for n, p in predict.items()}
    y = [r['good'] for r in test]
    for other in ('length', 'length+p_true_7b'):
        if other != chosen:
            a, b = predict[chosen]['test'], predict[other]['test']
            paired = [{'paper': r['paper'], 'i': i} for i, r in enumerate(test)]
            report[f'test_{chosen}_minus_{other}'] = {
                'auroc_ci95': interval(paired, lambda s: auroc([a[t['i']] for t in s], [y[t['i']] for t in s]) - auroc([b[t['i']] for t in s], [y[t['i']] for t in s])),
                'brier_ci95': interval(paired, lambda s: mean([(a[t['i']] - y[t['i']]) ** 2 - (b[t['i']] - y[t['i']]) ** 2 for t in s]))}
    order = sorted(range(len(test)), key=lambda i: predict[chosen]['test'][i])
    report['test_reliability_chosen'] = [[mean([predict[chosen]['test'][i] for i in order[k * 30:k * 30 + 30]]), mean([y[i] for i in order[k * 30:k * 30 + 30]])] for k in range(5)]
    write_json(FOLDER / 'trained-analysis.json', report)
    json.dump(predict, (FOLDER / 'predictions.json').open('w'))
    print(json.dumps(report, indent=1))


if __name__ == '__main__':
    main()
