"""Label every suggestion at 10, 30 and 60 words, so we can ask where it goes wrong and whether to show less (Claude judge).

A 60-word suggestion is also cut to its first 30 and 10 words, and a 30-word one to its first 10. The author's text is
cut to the same length. Full versions are relabeled in the same shuffled batches, so all labels are comparable.

The decision rule below was fixed before any cut was labeled. scripts/analyze_ms4_cuts.py applies it:
  - P(acceptable) at each length comes from a logistic map fit on dev. Signals are chosen by paper-level
    cross-validated Brier on dev: length plus up to two of sample agreement, numbers supported, P(True) 7B and
    P(True) 7B with samples.
  - Showing k words is worth +k if acceptable and -k if not. So the expected value is k * (2p - 1), and the system
    shows the length with the highest positive value, or nothing.
  - Primary comparison on test: this rule against "full length or nothing" with the same map.
    Controls that need no signal: always full, always the first 10 words, and the same rule using length alone.

    python scripts/label_ms4_cuts.py dev
    python scripts/label_ms4_cuts.py test
    python scripts/label_ms4_cuts.py test claude-sonnet-5-5 sonnet     # second judge
"""
from concurrent.futures import ThreadPoolExecutor
import csv
from pathlib import Path
import random
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT / 'scripts'), str(ROOT)]
from analyze_ms4_labels import sheet
from label_with_claude import ask

LENGTHS = (10, 30, 60)


def first(text, k):
    return ' '.join(text.split()[:k])


def main():
    split = sys.argv[1]
    # optional second judge: a model name and a short tag for the file, e.g. claude-sonnet-5-5 sonnet
    model, tag = sys.argv[2:4] if len(sys.argv) > 2 else ('claude-opus-5-5', '')
    rows = [(e, k, {**r, 'model_continuation': first(r['model_continuation'], k) or '(empty)',
                    'author_continuation': first(r['author_continuation'], k)})
            for e, r in sorted(sheet(f'ai-{split}-150.csv').items()) for k in LENGTHS if k <= int(r['target_words'])]
    random.Random(5300).shuffle(rows)
    batches = [[r for _, _, r in rows[i:i + 10]] for i in range(0, len(rows), 10)]
    with ThreadPoolExecutor(4) as pool:
        answers = [x for part in pool.map(lambda b: ask('acceptable', b, model), batches) for x in part]
    out = ROOT / f'results/ms4-cuts/{split}-labels{"-" + tag if tag else ""}.csv'
    out.parent.mkdir(exist_ok=True)
    with out.open('w', newline='', encoding='utf-8-sig') as file:
        writer = csv.writer(file)
        writer.writerow(['example_id', 'words', 'acceptable', 'error_type', 'notes'])
        for (e, k, _), a in sorted(zip(rows, answers), key=lambda x: x[0][:2]):
            writer.writerow([e, k, a['acceptable'], a['error_type'], a['note']])
    print(out.name, len(rows), 'texts labeled')


if __name__ == '__main__':
    main()
