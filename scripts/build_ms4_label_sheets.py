"""Build the label sheets for the final MS4 system (LoRA + BM25).

ai-dev-150.csv and ai-test-150.csv hold every suggestion, for an AI judge. The 30-row human
sheets hold the same test rows (10 per target length), to check the AI labels against people.
Confidence scores are left out so no rater can see them.

    python scripts/build_ms4_label_sheets.py
"""
import csv
import hashlib
import json
from pathlib import Path
import random
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from common import read_jsonl

OUT = ROOT / 'results/ms4-labels'
FIELDS = ['example_id', 'target_words', 'prefix', 'retrieved_passage', 'model_continuation',
          'author_continuation', 'acceptable', 'error_type', 'notes', 'prediction_sha256']


def rows_for(split):
    predictions = {r['example_id']: r['prediction'] for r in read_jsonl(
        ROOT / f'results/ms4/{split}-ft-prefix-epoch-1-bm25-predictions.jsonl')}
    if split == 'test':
        passages = read_jsonl(ROOT / 'results/ms3/test-bm25-default-passages.jsonl')
    else:  # dev passages: same prompts as the final system (identical input hash)
        passages = json.loads((ROOT / 'results/ms3-generator-7b/bm25-inputs.json').read_text())
    passages = {r['example_id']: r['retrieved'] for r in passages}
    rows = []
    for g in read_jsonl(ROOT / f'data/processed/{split}.jsonl'):
        e = g['example_id']
        earlier = {c['paragraph_index']: c['text'] for c in g['context']}
        rows.append({'example_id': e, 'target_words': g['target_words'], 'prefix': g['prefix'],
                     'retrieved_passage': '\n\n'.join(earlier[p['paragraph_index']] for p in passages[e]),
                     'model_continuation': predictions[e], 'author_continuation': g['target'],
                     'acceptable': '', 'error_type': '', 'notes': '',
                     'prediction_sha256': hashlib.sha256(predictions[e].encode()).hexdigest()})
    return rows


test, dev, rng = rows_for('test'), rows_for('dev'), random.Random(5300)
rng.shuffle(test)
human = [r for n in (10, 30, 60) for r in [x for x in test if x['target_words'] == n][:10]]
rng.shuffle(human)
sheets = {'ai-dev-150.csv': dev, 'ai-test-150.csv': test, 'rater-a-30.csv': human, 'rater-b-30.csv': human}
OUT.mkdir(parents=True, exist_ok=True)
for name in sheets:
    if (OUT / name).exists():
        sys.exit(f'{OUT / name} exists; move it first so labels are not overwritten')
for name, rows in sheets.items():
    with (OUT / name).open('w', newline='', encoding='utf-8-sig') as file:
        writer = csv.DictWriter(file, FIELDS)
        writer.writeheader()
        writer.writerows(rows)
    print(name, len(rows))
