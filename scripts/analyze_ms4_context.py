"""Extension 3 analysis: missing context, unused context, and agreement across passages (CPU).

Low confidence = the dev bottom 30% of sample agreement within each length. Test uses the same dev cutoffs.
Decision rule, fixed before any result: on low-confidence dev cases, take the usable fix (top3, neighbors or cad) with
the most acceptable suggestions; ROUGE-L breaks ties. If it doesn't beat the saved system, keep the saved system.

    python scripts/analyze_ms4_context.py
"""
import contextlib
import csv
import io
import json
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT / 'scripts'), str(ROOT)]
from analyze_ms4_labels import auroc, fit_many, sheet
from common import mean, read_jsonl, write_json
from explore_ms4_low_confidence import data, interval

FOLDER = ROOT / 'results/ms4-context'
CONDITIONS = ['bm25', 'none', 'random1', 'top3', 'random3', 'neighbors', 'oracle', 'cad']
FIXES = ['top3', 'neighbors', 'cad']


def predictions(split, condition):
    path = ROOT / f'results/ms4/{split}-ft-prefix-epoch-1-bm25-predictions.jsonl' if condition == 'bm25' \
        else FOLDER / f'{split}-{condition}-predictions.jsonl'
    return {r['example_id']: r['prediction'] for r in read_jsonl(path)}


def cutoffs():
    out = {}
    for n in (10, 30, 60):
        values = sorted(r['consistency'] for r in data['dev'] if r['length'] == n)
        out[n] = values[int(0.3 * len(values)) - 1]
    return out


def low_confidence(split):
    cut = cutoffs()
    return [r['id'] for r in data[split] if r['consistency'] <= cut[r['length']]]


def labels(split):
    path, out = FOLDER / f'{split}-labels.csv', {}
    if path.exists():
        for r in csv.DictReader(path.open(encoding='utf-8-sig')):
            out.setdefault(r['condition'], {})[r['example_id']] = float(r['acceptable'])
    return out


def difference(rows, a, b):
    """Paired difference in acceptable rate, a minus b, resampling papers."""
    use = [{**r, 'd': a[r['id']] - b[r['id']]} for r in rows if r['id'] in a and r['id'] in b]
    f = lambda s: mean([r['d'] for r in s]) if s else float('nan')
    return {'n': len(use), 'value': f(use), 'ci95': interval(use, f),
            'fixed': sum(r['d'] > 0 for r in use), 'broken': sum(r['d'] < 0 for r in use)}


def main():
    with contextlib.redirect_stderr(io.StringIO()):  # hides a harmless NumPy version warning on some machines
        from rouge_score import rouge_scorer
    scorer = rouge_scorer.RougeScorer(['rougeL'], use_stemmer=True)
    rouge = lambda a, b: scorer.score(a, b)['rougeL'].fmeasure
    report = {'low_confidence_n': {s: len(low_confidence(s)) for s in data}}

    # cause 2: more or better context
    for split in ('dev', 'test'):
        lab = labels(split)
        if not lab:
            continue
        rows, out = data[split], report.setdefault('context', {}).setdefault(split, {})
        for c, values in lab.items():
            out[c] = {'acceptable': mean(list(values.values())), 'minus_bm25': difference(rows, values, lab['bm25'])}
        for a, b in (('top3', 'random3'), ('bm25', 'random1')):
            if a in lab and b in lab:
                out[f'{a}_minus_{b}'] = difference(rows, lab[a], lab[b])
        if split == 'dev':
            scores = {c: {r['example_id']: r['rougeL_f1'] for r in read_jsonl(FOLDER / f'dev-{c}-scores.jsonl')} for c in FIXES}
            low = low_confidence('dev')
            best = max(FIXES, key=lambda c: (out[c]['acceptable'], mean([scores[c][e] for e in low])))
            report['chosen_fix'] = best if out[best]['acceptable'] > out['bm25']['acceptable'] else 'bm25 (no fix helped)'

    # cause 3: is the passage used? `effect` is how much the passage raises the log-probability per token
    for split, rows in data.items():
        use = {r['example_id']: r for r in read_jsonl(FOLDER / f'{split}-passage-use.jsonl')}
        ai, enough = sheet(f'ai-{split}-150.csv'), sheet(f'ai-{split}-sufficiency.csv')
        for r in rows:
            u, a = use[r['id']]['suggestion'], use[r['id']]['author']
            r['good'], r['enough'] = float(ai[r['id']]['acceptable']), enough[r['id']]['sufficiency']
            for name, x in (('suggestion', u), ('author', a)):
                r[f'{name}_effect_removed'] = x['logp']['bm25'] - x['logp']['none'] if x else float('nan')
                r[f'{name}_effect_swapped'] = x['logp']['bm25'] - x['logp']['random1'] if x else float('nan')
            r['attention_ratio'] = mean(u['attention_passage']) / u['uniform'] if u else float('nan')
            r['lookback'] = mean(u['lookback']) if u else float('nan')
        keys = ['suggestion_effect_removed', 'suggestion_effect_swapped', 'author_effect_removed', 'author_effect_swapped',
                'attention_ratio', 'lookback']
        clean = lambda s, k: [r[k] for r in s if r[k] == r[k]]
        avg = lambda s, k: mean(clean(s, k)) if clean(s, k) else float('nan')
        out = report.setdefault('passage_use', {})[split] = {}
        groups = {'all': lambda r: True, 'none': lambda r: r['enough'] == 'none', 'partial': lambda r: r['enough'] == 'partial',
                  'full': lambda r: r['enough'] == 'full', 'full_acceptable': lambda r: r['enough'] == 'full' and r['good'],
                  'full_unacceptable': lambda r: r['enough'] == 'full' and not r['good']}
        for name, test in groups.items():
            some = [r for r in rows if test(r)]
            out[name] = {'n': len(some), **{k: {'mean': avg(some, k), 'ci95': interval(some, lambda s: avg(s, k))} for k in keys}}
        # signals: agreement across passages, and passage effect
        others = [predictions(split, c) for c in ('none', 'random1', 'top3', 'neighbors')]
        ours = predictions(split, 'bm25')
        for r in rows:
            r['passage_agreement'] = mean([rouge(ours[r['id']], o[r['id']]) for o in others])
        good = lambda s: [r['good'] for r in s]
        report.setdefault('signals', {})[split] = {k: {
            'auroc': auroc(clean(rows, k), good([r for r in rows if r[k] == r[k]])),
            'ci95': interval(rows, lambda s: auroc(clean(s, k), good([r for r in s if r[k] == r[k]])))}
            for k in ('passage_agreement', 'suggestion_effect_removed', 'attention_ratio', 'lookback')}
    # do the new signals add anything to length? fit on dev, test on test
    length, good = (lambda r: [float(r['length'] == 30), float(r['length'] == 60)]), (lambda s: [r['good'] for r in s])
    for name in ('length', 'passage_agreement', 'attention_ratio', 'lookback'):
        f = lambda r: length(r) + ([] if name == 'length' else [r[name] if r[name] == r[name] else 0.4])
        model = fit_many([f(r) for r in data['dev']], good(data['dev']))
        for r in data['test']:
            r['p_' + name] = model(f(r))
        area = lambda s: auroc([r['p_' + name] for r in s], good(s))
        report.setdefault('with_length_test', {})[name] = {'auroc': area(data['test']), 'minus_length_ci95': interval(
            data['test'], lambda s: area(s) - auroc([r['p_length'] for r in s], good(s)))}
    write_json(FOLDER / 'context-analysis.json', report)
    print(json.dumps(report, indent=1))


if __name__ == '__main__':
    main()
