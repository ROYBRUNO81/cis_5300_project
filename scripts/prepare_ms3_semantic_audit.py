"""Create separate gold, blinded ratings, and unblinding CSVs for MS3."""
import argparse
import csv
import hashlib
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from common import read_jsonl

SYSTEMS = {
    'prefix': 'results/strong-test.jsonl',
    'bm25': 'results/ms3/test-bm25-default-predictions.jsonl',
    'dense': 'results/ms3/test-dense-predictions.jsonl',
    'recent': 'results/ms3-hybrid/test-recent-predictions.jsonl',
}


DEV_SYSTEMS = {
    'prefix': 'results/ms3-utility/dev-prefix-predictions.jsonl',
    'bm25': 'results/ms3-utility/dev-bm25-predictions.jsonl',
    'dense': 'results/ms3-fragments/dev-dense-paragraph-predictions.jsonl',
    'fragment': 'results/ms3-fragments/dev-fragment-predictions.jsonl',
}


def order(*parts):
    return hashlib.sha256(':'.join(('5300', *parts)).encode()).hexdigest()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output', type=Path, required=True)
    parser.add_argument('--split', choices=['test', 'dev'], default='test')
    args = parser.parse_args()
    gold = read_jsonl(ROOT / f'data/processed/{args.split}.jsonl')
    sources = DEV_SYSTEMS if args.split == 'dev' else SYSTEMS
    systems = {name: {r['example_id']: r['prediction'] for r in read_jsonl(ROOT / path)}
               for name, path in sources.items()}
    ids = {r['example_id'] for r in gold}
    if any(set(predictions) != ids for predictions in systems.values()):
        parser.error('prediction IDs must match the selected split')
    papers = sorted({r['paper_id'] for r in gold}, key=order)
    sample = [min((r for r in gold if r['paper_id'] == paper),
                  key=lambda r: order(r['example_id'])) for paper in papers]
    args.output.mkdir(parents=True, exist_ok=False)
    references, ratings, key = [], [], []
    for r in sample:
        example_id = r['example_id']
        references.append([example_id, r['domain'], r['target_words'], r['prefix'],
                           r['target'], '', '', ''])
        candidates = sorted(systems, key=lambda name: order(example_id, name))
        for letter, name in zip('ABCD', candidates):
            ratings.append([example_id, letter, systems[name][example_id], '', '', '', '', ''])
            key.append([example_id, letter, name])
    for file, header, rows in [
        ('01-reference-units.csv',
         ['example_id', 'domain', 'target_words', 'prefix', 'gold', 'numbered_gold_units',
          'unit_evidence_availability', 'evidence_paragraph_ids'], references),
        ('02-blinded-ratings.csv',
         ['example_id', 'candidate', 'continuation', 'preserved_unit_ids', 'omitted_unit_ids',
          'contradicted_unit_ids', 'new_claims_and_support', 'notes'], ratings),
        ('03-unblinding-key.csv', ['example_id', 'candidate', 'system'], key),
    ]:
        with (args.output / file).open('w', newline='', encoding='utf-8') as stream:
            writer = csv.writer(stream)
            writer.writerow(header)
            writer.writerows(rows)
    print(f'Prepared {len(sample)} papers and {len(ratings)} ratings in {args.output}')


if __name__ == '__main__':
    main()
