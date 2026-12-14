"""Claude labels for the Extension 3 outputs, on low-confidence examples only.

The saved system is relabeled together with the new outputs, all shuffled into the same batches. The judge always
sees the original BM25 passage, so nothing tells it which condition it is reading. Identical texts are labeled once.

    python scripts/label_ms4_contexts.py dev
    python scripts/label_ms4_contexts.py test --only top3
"""
import argparse
from concurrent.futures import ThreadPoolExecutor
import csv
from pathlib import Path
import random
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT / 'scripts'), str(ROOT)]
from analyze_ms4_context import CONDITIONS, low_confidence, predictions
from analyze_ms4_labels import sheet
from label_with_claude import ask


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('split', choices=['dev', 'test'])
    parser.add_argument('--only', choices=['top3', 'neighbors', 'cad'], help='required for test: the fix chosen on dev')
    parser.add_argument('--model', default='claude-opus-5-5')
    parser.add_argument('--workers', type=int, default=3)
    args = parser.parse_args()
    if args.split == 'test' and not args.only:
        parser.error('choose the fix on dev first, then pass it with --only')
    conditions = ['bm25', args.only] if args.only else CONDITIONS
    source, texts = sheet(f'ai-{args.split}-150.csv'), {c: predictions(args.split, c) for c in conditions}
    items = {}
    for e in low_confidence(args.split):
        for c in conditions:
            items.setdefault((e, texts[c][e]), []).append(c)
    keys = sorted(items)
    random.Random(5300).shuffle(keys)
    rows = [{**source[e], 'model_continuation': text or '(empty)'} for e, text in keys]
    batches = [rows[i:i + 10] for i in range(0, len(rows), 10)]
    with ThreadPoolExecutor(args.workers) as pool:
        answers = [x for part in pool.map(lambda b: ask('acceptable', b, args.model), batches) for x in part]
    out = ROOT / f'results/ms4-context/{args.split}-labels.csv'
    with out.open('w', newline='', encoding='utf-8-sig') as file:
        writer = csv.writer(file)
        writer.writerow(['example_id', 'condition', 'acceptable', 'error_type', 'notes', 'text'])
        for (e, text), a in sorted(zip(keys, answers), key=lambda x: x[0]):
            for c in items[e, text]:
                writer.writerow([e, c, a['acceptable'], a['error_type'], a['note'], text])
    print(out.name, len(rows), 'distinct texts labeled')


if __name__ == '__main__':
    main()
