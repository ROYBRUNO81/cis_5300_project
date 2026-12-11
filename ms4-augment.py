"""Build extra fine-tuning examples from TRAINING papers only.

Every eligible earlier paragraph saved in train.jsonl becomes a new target
paragraph, cut with the same rules as scripts/build_dataset.py (>=60 words,
>=3 preceding paragraphs, not the abstract, >=15 prefix words, 10/30/60-word
target). Its context is the paragraphs before it in the same paper. Dev and
test papers are never read, so the paper-disjoint split is preserved.

    python ms4-augment.py --train data/processed/train.jsonl \
        --output data/ms4/train-augmented.jsonl
"""
import argparse
import random
from collections import defaultdict
from pathlib import Path

from common import read_jsonl, write_jsonl

TARGET_LENGTHS = [10, 30, 60]
MIN_PREFIX_WORDS = 15
MIN_TARGET_PARAGRAPH_WORDS = 60
MIN_PRECEDING_PARAGRAPHS = 3


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--train', required=True)
    parser.add_argument('--output', required=True)
    parser.add_argument('--seed', type=int, default=5300)
    parser.add_argument('--include-original', action='store_true',
                        help='also copy the original 1,182 training rows')
    args = parser.parse_args()
    rng = random.Random(args.seed)
    rows = read_jsonl(args.train)
    by_paper = defaultdict(list)
    for row in rows:
        by_paper[row['paper_id']].append(row)
    original_targets = {(r['paper_id'], r['paragraph_index']) for r in rows}
    output = list(rows) if args.include_original else []
    for paper_id in sorted(by_paper):
        paper_rows = by_paper[paper_id]
        # the latest original example sees the longest run of earlier paragraphs.
        latest = max(paper_rows, key=lambda r: r['paragraph_index'])
        paragraphs = sorted(latest['context'], key=lambda p: p['paragraph_index'])
        for position, paragraph in enumerate(paragraphs):
            words = paragraph['text'].split()
            if (position < MIN_PRECEDING_PARAGRAPHS or paragraph['section'] == 'Abstract'
                    or len(words) < MIN_TARGET_PARAGRAPH_WORDS
                    or (paper_id, paragraph['paragraph_index']) in original_targets):
                continue
            length = rng.choice([n for n in TARGET_LENGTHS if len(words) >= MIN_PREFIX_WORDS + n])
            cut = rng.randint(MIN_PREFIX_WORDS, len(words) - length)
            output.append({
                'example_id': f"{paper_id}:aug{paragraph['paragraph_index']}",
                'paper_id': paper_id, 'domain': latest['domain'], 'title': latest['title'],
                'section': paragraph['section'], 'paragraph_index': paragraph['paragraph_index'],
                'prefix': ' '.join(words[:cut]), 'target': ' '.join(words[cut:cut + length]),
                'target_words': length, 'context': paragraphs[:position],
            })
    Path(args.output).parent.mkdir(parents=True, exist_ok=True)
    write_jsonl(args.output, output)
    counts = defaultdict(int)
    for row in output:
        counts[row['target_words']] += 1
    print(f'{len(output)} examples from {len(by_paper)} training papers; by length {dict(counts)}')


if __name__ == '__main__':
    main()
