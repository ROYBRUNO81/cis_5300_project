"""Build the human-label sheets for the final MS4 system (LoRA + BM25, test).

Sheet A has all 150 test suggestions; sheet B is a 30-row overlap (10 per target length)
for inter-annotator agreement. Confidence scores are left out so raters cannot see them.

    python scripts/build_ms4_label_sheets.py
"""
import csv
import hashlib
from pathlib import Path
import random
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from common import read_jsonl

OUT = ROOT / 'results/ms4-labels'
FIELDS = ['example_id', 'target_words', 'prefix', 'retrieved_passage', 'model_continuation',
          'author_continuation', 'acceptable', 'error_type', 'notes', 'prediction_sha256']

gold = read_jsonl(ROOT / 'data/processed/test.jsonl')
predictions = {r['example_id']: r['prediction'] for r in read_jsonl(
    ROOT / 'results/ms4/test-ft-prefix-epoch-1-bm25-predictions.jsonl')}
passages = {r['example_id']: r['retrieved'] for r in read_jsonl(
    ROOT / 'results/ms3/test-bm25-default-passages.jsonl')}
rows = []
for g in gold:
    e = g['example_id']
    earlier = {c['paragraph_index']: c['text'] for c in g['context']}
    rows.append({'example_id': e, 'target_words': g['target_words'], 'prefix': g['prefix'],
                 'retrieved_passage': '\n\n'.join(earlier[p['paragraph_index']] for p in passages[e]),
                 'model_continuation': predictions[e], 'author_continuation': g['target'],
                 'acceptable': '', 'error_type': '', 'notes': '',
                 'prediction_sha256': hashlib.sha256(predictions[e].encode()).hexdigest()})
rng = random.Random(5300)
rng.shuffle(rows)
overlap = [r for n in (10, 30, 60) for r in [x for x in rows if x['target_words'] == n][:10]]
rng.shuffle(overlap)
OUT.mkdir(parents=True, exist_ok=True)
for name, subset in (('rater-a-150.csv', rows), ('rater-b-30.csv', overlap)):
    if (OUT / name).exists():
        sys.exit(f'{OUT / name} exists; move it first so labels are not overwritten')
for name, subset in (('rater-a-150.csv', rows), ('rater-b-30.csv', overlap)):
    with (OUT / name).open('w', newline='', encoding='utf-8-sig') as file:
        writer = csv.DictWriter(file, FIELDS)
        writer.writeheader()
        writer.writerows(subset)
    print(name, len(subset))
