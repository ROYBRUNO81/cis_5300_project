"""Extension 4 analysis: does predicting in steps help, and what makes it help? (CPU)

Fixed before any result:
  1. New search: own-again minus own-once. It goes on to test only if it has more acceptable suggestions on dev.
  2. Writer corrects: author-once minus own-once. Reported on dev and test either way.
  Both use all requests for 30 or 60 words. Intervals resample papers.
Everything else is exploratory: results by whether the system's first 10 words were acceptable (labels from ms4-cuts), searching again only
when the draft's token probability is below the dev median (FLARE's idea), and whether quality holds one step later.

    python scripts/analyze_ms4_next_step.py
"""
import csv
import json
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT / 'scripts'), str(ROOT)]
from common import mean, write_json
from explore_ms4_low_confidence import interval
from label_ms4_next_step import FOLDER, load


def read(path):
    with path.open(encoding='utf-8-sig') as file:
        return list(csv.DictReader(file))


def rate(rows, arm):
    use = [r for r in rows if arm in r]
    f = lambda s: mean([r[arm] for r in s]) if s else float('nan')
    return {'n': len(use), 'acceptable': f(use), 'ci95': interval(use, f)} if use else None


def compare(rows, a, b):
    use = [{**r, 'd': r[a] - r[b]} for r in rows if a in r and b in r]
    f = lambda s: mean([r['d'] for r in s]) if s else float('nan')
    return {'n': len(use), 'value': f(use), 'ci95': interval(use, f),
            'fixed': sum(r['d'] > 0 for r in use), 'broken': sum(r['d'] < 0 for r in use)} if use else None


def main(tag=''):
    """tag='-sonnet' redoes everything with the second judge's labels."""
    report, median = {}, None
    for split in ('dev', 'test'):
        if not (FOLDER / f'{split}-labels{tag}.csv').exists():
            continue
        start = {r['example_id']: float(r['acceptable']) for r in read(ROOT / f'results/ms4-cuts/{split}-labels{tag}.csv') if r['words'] == '10'}
        rows = {}
        for x in read(FOLDER / f'{split}-labels{tag}.csv'):
            e = x['example_id']
            rows.setdefault(e, {'id': e, 'paper': e.rsplit(':', 1)[0], 'first10': start[e]})[x['arm']] = float(x['acceptable'])
        rows = [rows[e] for e in sorted(rows)]
        draft, once = load(split, 'own-once', 'predictions'), load(split, 'own-once', 'steps')
        if median is None:
            assert split == 'dev', 'label dev first'
            values = sorted(draft[r['id']]['confidence'] for r in rows)
            median = values[len(values) // 2]
        for r in rows:
            r['low'] = draft[r['id']]['confidence'] < median
            if 'own-again' in r:
                r['own-active'] = r['own-again'] if r['low'] else r['own-once']
        groups = {'all': rows, 'first10_acceptable': [r for r in rows if r['first10']], 'first10_unacceptable': [r for r in rows if not r['first10']]}
        out = report[split] = {'arms': {g: {a: rate(s, a) for a in ('first10', 'own-once', 'own-again', 'own-active', 'author-once', 'author-again', 'author20-once')}
                                        for g, s in groups.items()},
            'primary_new_search': compare(rows, 'own-again', 'own-once'),
            'primary_writer_corrects': compare(rows, 'author-once', 'own-once'),
            'writer_corrects_by_first10': {g: compare(s, 'author-once', 'own-once') for g, s in groups.items() if g != 'all'},
            'new_search_after_correction': compare(rows, 'author-again', 'author-once'),
            'new_search_only_when_unsure': compare(rows, 'own-active', 'own-once'),
            'one_step_later': compare(rows, 'author20-once', 'author-once')}
        if 'own-again' in rows[0]:
            again = load(split, 'own-again', 'steps')
            out['passage_changed'] = sum(once[r['id']]['passage'] != again[r['id']]['passage'] for r in rows)
        if split == 'dev':
            report['new_search_goes_to_test'] = out['primary_new_search']['value'] > 0
    if tag:
        return report
    report['second_judge'] = main('-sonnet') if (FOLDER / 'dev-labels-sonnet.csv').exists() else None
    report['second_judge'] and report['second_judge'].pop('new_search_goes_to_test')
    write_json(FOLDER / 'next-step-analysis.json', report)
    print(json.dumps(report, indent=1))
    print('Label test with' + ('' if report['new_search_goes_to_test'] else 'out') + ' --again')


if __name__ == '__main__':
    main()
