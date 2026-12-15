"""Sheet of train-paper suggestions for training a confidence predictor (CPU).

These come from the frozen MS3 system (Qwen2.5-1.5B + BM25 top 1), not the LoRA system: LoRA was trained on these
papers, so its train outputs would look better than they are. The passage is chosen exactly as ms3-retrieve.py does.

    python scripts/build_ms4_train_sheet.py
    python scripts/build_ms4_train_sheet.py extra   # 2,400 more train-paper examples (ms4-augment.py, seed 5300 sample)
"""
import csv
import hashlib
import importlib.util
import json
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from common import read_jsonl

spec = importlib.util.spec_from_file_location('retrieve', ROOT / 'ms3-retrieve.py')
retrieve = importlib.util.module_from_spec(spec)
spec.loader.exec_module(retrieve)
FIELDS = ['example_id', 'target_words', 'prefix', 'retrieved_passage', 'model_continuation',
          'author_continuation', 'acceptable', 'error_type', 'notes', 'prediction_sha256']
config = json.loads((ROOT / 'ms3-config.json').read_text())['bm25']
EXTRA = len(sys.argv) > 1 and sys.argv[1] == 'extra'
predictions = {r['example_id']: r['prediction'] for r in read_jsonl(
    ROOT / ('results/ms4-trained/train-extra-predictions.jsonl' if EXTRA else 'results/ms4-confidence/train-bm25-predictions.jsonl'))}


def top1(g):
    candidates = sorted((p for p in g['context'] if p['text'].strip()), key=lambda p: p['paragraph_index'])
    if not candidates:
        return ''
    scores = retrieve.bm25(g['prefix'], [p['text'] for p in candidates], **config)
    return candidates[min(range(len(candidates)), key=lambda i: (-scores[i], -candidates[i]['paragraph_index']))]['text']


# check: the same rule gives the passages in the dev sheet
with (ROOT / 'results/ms4-labels/ai-dev-150.csv').open(encoding='utf-8-sig') as file:
    saved = {r['example_id']: r['retrieved_passage'] for r in csv.DictReader(file)}
same = sum(top1(g) == saved[g['example_id']] for g in read_jsonl(ROOT / 'data/processed/dev.jsonl'))
print('dev passages reproduced:', same, 'of 150')
assert same >= 148
rows = []
# the augmented file is made by ms4-augment.py; the predictions hold the 2,400 sampled IDs
for g in read_jsonl(ROOT / ('data/ms4/train-augmented.jsonl' if EXTRA else 'data/processed/train.jsonl')):
    if g['example_id'] not in predictions:
        continue
    e, passage = g['example_id'], top1(g)
    rows.append({'example_id': e, 'target_words': g['target_words'], 'prefix': g['prefix'], 'retrieved_passage': passage,
                 'model_continuation': predictions[e], 'author_continuation': g['target'], 'acceptable': '', 'error_type': '', 'notes': '',
                 'prediction_sha256': hashlib.sha256(predictions[e].encode()).hexdigest()})
out = ROOT / 'results/ms4-labels' / ('ai-train-extra-2400.csv' if EXTRA else 'ai-train-1182.csv')
if out.exists():
    sys.exit(f'{out} exists')
with out.open('w', newline='', encoding='utf-8-sig') as file:
    writer = csv.DictWriter(file, FIELDS)
    writer.writeheader()
    writer.writerows(rows)
print(out.name, len(rows))
