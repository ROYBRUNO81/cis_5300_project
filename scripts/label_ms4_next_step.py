"""Claude labels for Extension 4: could the author keep the next 10 words?

All arms are shuffled together. The judge sees the words already written but is told not to rate them. It also sees
every passage any arm used for that request, so a detail from a newly found passage isn't called invented.
Identical texts are labeled once.

    python scripts/label_ms4_next_step.py dev
    python scripts/label_ms4_next_step.py test            # add --again only if dev chose the new search
"""
import argparse
from concurrent.futures import ThreadPoolExecutor
import csv
from pathlib import Path
import random
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT / 'scripts'), str(ROOT)]
from common import read_jsonl
import label_with_claude as judge

FOLDER = ROOT / 'results/ms4-next-step'
ONCE, AGAIN = ['own-once', 'author-once', 'author20-once'], ['own-again', 'author-again']
NOTE = '''
In this task the PREFIX ends with a part marked [[like this]]. Those words were already written. Do not rate them, even if
they are wrong. Rate only whether the SUGGESTION is a good next step after them. AUTHOR is the author's real text
starting from the same place as the [[marked]] part, so compare the SUGGESTION with the part of AUTHOR that comes next.
'''


def load(split, arm, kind):
    return {r['example_id']: r for r in read_jsonl(FOLDER / f'{split}-{arm}-{kind}.jsonl')}


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('split', choices=['dev', 'test'])
    parser.add_argument('--again', action='store_true', help='test only: also label the new-search arms')
    parser.add_argument('--judge', default='claude-opus-5-5', help='second judge: claude-sonnet-5-5 (file gets -sonnet)')
    args = parser.parse_args()
    tag = '-' + args.judge.split('-')[1] if args.judge != 'claude-opus-5-5' else ''
    out = FOLDER / f'{args.split}-labels{tag}.csv'
    if out.exists():
        parser.error(f'{out} exists; labels are made once')
    arms = ONCE + AGAIN if args.split == 'dev' or args.again else ONCE
    gold = {r['example_id']: r for r in read_jsonl(ROOT / f'data/processed/{args.split}.jsonl')}
    steps = {a: load(args.split, a, 'steps') for a in arms}
    texts = {a: load(args.split, a, 'predictions') for a in arms}
    items = {}
    for a in arms:
        for e in steps[a]:
            items.setdefault((e, steps[a][e]['written'], texts[a][e]['prediction']), []).append(a)
    keys = sorted(items)
    random.Random(5300).shuffle(keys)
    rows = []
    for e, written, text in keys:
        passages = dict.fromkeys(steps[a][e]['passage'] for a in arms)
        rows.append({'prefix': f"{gold[e]['prefix']} [[{written}]]", 'retrieved_passage': '\n\n'.join(p for p in passages if p) or '(none)',
                     'model_continuation': text or '(empty)',
                     'author_continuation': ' '.join(gold[e]['target'].split()[:len(written.split()) + 10])})
    judge.ACCEPTABLE = judge.ACCEPTABLE.replace('\nReply with only', NOTE + '\nReply with only')
    assert NOTE in judge.ACCEPTABLE
    batches = [rows[i:i + 10] for i in range(0, len(rows), 10)]
    with ThreadPoolExecutor(4) as pool:
        answers = [x for part in pool.map(lambda b: judge.ask('acceptable', b, args.judge), batches) for x in part]
    with out.open('w', newline='', encoding='utf-8-sig') as file:
        writer = csv.writer(file)
        writer.writerow(['example_id', 'arm', 'acceptable', 'error_type', 'notes', 'written', 'text'])
        for key, a in sorted(zip(keys, answers), key=lambda x: x[0]):
            for arm in items[key]:
                writer.writerow([key[0], arm, a['acceptable'], a['error_type'], a['note'], key[1], key[2]])
    print(out.name, len(rows), 'distinct texts labeled')


if __name__ == '__main__':
    main()
