"""Aggregate locked blinded claim annotations and paired paper differences."""
import argparse
from collections import defaultdict
import csv
import json
from pathlib import Path
import random
import re
from statistics import mean


def read(path):
    with path.open(newline='', encoding='utf-8') as stream:
        return list(csv.DictReader(stream))


def bootstrap(values):
    rng = random.Random(5300)
    estimates = sorted(mean(rng.choices(values, k=len(values))) for _ in range(10000))
    return [estimates[250], estimates[9749]]


def score(folder):
    gold = {row['example_id']: row for row in read(folder / '01-reference-units.csv')}
    key = {(row['example_id'], row['candidate']): row['system']
           for row in read(folder / '03-unblinding-key.csv')}
    ratings = {}
    for row in read(folder / '02-blinded-ratings.csv'):
        item = (row['example_id'], row['candidate'])
        if item in ratings or item not in key:
            raise ValueError(f'Duplicate or unknown rating {item}')
        ratings[item] = row
    if ratings.keys() != key.keys():
        raise ValueError('Ratings must match the unblinding key')
    units = {}
    for k, row in gold.items():
        raw = row['numbered_gold_units'].strip()
        if raw == 'NONE':
            continue
        parts = raw.splitlines()
        labels = [re.fullmatch(r'([1-9]\d*):\s*(\S.*)', line.strip()) for line in parts]
        if not parts or not all(labels) or [int(m[1]) for m in labels] != list(range(1, len(parts) + 1)):
            raise ValueError(f'{k}: enter numbered gold units or NONE')
        units[k] = set(range(1, len(parts) + 1))
    systems = defaultdict(dict)
    for (k, candidate), row in ratings.items():
        if k not in units:
            continue
        groups = [set(map(int, re.findall(r'\d+', row[column])))
                  for column in ('preserved_unit_ids', 'omitted_unit_ids', 'contradicted_unit_ids')]
        if set.union(*groups) != units[k] or sum(map(len, groups)) != len(units[k]):
            raise ValueError(f'{k} {candidate}: assign each unit exactly once')
        systems[key[k, candidate]][k] = {'recall': len(groups[0]) / len(units[k]),
                                         'contradiction': float(bool(groups[2]))}
    if not units or 'bm25' not in systems:
        raise ValueError('No scorable BM25 examples')
    report = {'n_examples': len(units), 'excluded_no_gold_units': len(gold) - len(units),
              'systems': {}, 'bm25_paired_recall_differences': {}}
    for name, rows in systems.items():
        if rows.keys() != units.keys():
            raise ValueError(f'Incomplete ratings for {name}')
        report['systems'][name] = {metric: mean(r[metric] for r in rows.values())
                                    for metric in ('recall', 'contradiction')}
        if name != 'bm25':
            delta = [systems['bm25'][k]['recall'] - rows[k]['recall'] for k in units]
            report['bm25_paired_recall_differences'][name] = {
                'mean': mean(delta), 'paper_bootstrap_95': bootstrap(delta)}
    return report


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('folder', type=Path)
    args = p.parse_args()
    output = json.dumps(score(args.folder), indent=2) + '\n'
    (args.folder / 'semantic-summary.json').write_text(output)
    print(output, end='')


if __name__ == '__main__':
    main()
