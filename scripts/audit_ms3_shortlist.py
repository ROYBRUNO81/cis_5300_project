"""Export fixed BM25 sentence selection for the saved claim audit."""
import csv
import json
from pathlib import Path
import runpy
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from tokenizers import Tokenizer
from urllib.request import urlretrieve

ROOT = Path(__file__).resolve().parents[1]
SOURCE = ROOT / 'results/ms3-fragment-semantic-audit/ai-audit'
OUTPUT = ROOT / 'results/ms3-shortlist-audit'
REVISION = '8faed761d45a263340a0528343f099c05c9a4323'


def main():
    bm25 = runpy.run_path(str(ROOT / 'ms3-retrieve.py'))['bm25']
    OUTPUT.mkdir(parents=True, exist_ok=True)
    tokenizer_path = OUTPUT / 'qwen-tokenizer.json'
    if not tokenizer_path.exists():
        urlretrieve(f'https://huggingface.co/Qwen/Qwen2.5-1.5B/resolve/{REVISION}/tokenizer.json', tokenizer_path)
    tokenizer = Tokenizer.from_file(str(tokenizer_path))
    data = {r['example_id']: r for r in map(json.loads, (ROOT / 'data/processed/dev.jsonl').open())}
    candidates = list(csv.DictReader((SOURCE / 'bm25-shortlist-diagnostic.csv').open()))
    # retain source offsets so an annotation can be checked against the exact excerpt.
    import re
    exported = {}
    for row in candidates:
        example = row['example']
        rank = int(row['bm25_rank'])
        text = row['full_candidate_before_token_cap']
        prefix = data[example]['prefix']
        token_ids = tokenizer.encode(text, add_special_tokens=False).ids
        cap = min(256, 2048 - len(tokenizer.encode(prefix, add_special_tokens=False).ids))
        head = tokenizer.decode(token_ids[:cap])
        spans = [(m.start(), m.end()) for m in re.finditer(r'.+?(?:[.!?](?=\s|$)|$)', text, re.S)]
        exported[example, rank] = dict(example=example, rank=rank,
            paragraph_index=int(row['paragraph_index']), full=text, head=head,
            tokens=len(token_ids), spans=spans)

    outputs = []
    for example in sorted({key[0] for key in exported}):
        items = [exported[example, rank] for rank in (1, 2, 3)]
        spans = [(item, start, end) for item in items for start, end in item['spans']]
        scores = bm25(data[example]['prefix'], [x[0]['full'][x[1]:x[2]] for x in spans], 1.2, .75)
        index = max(range(len(spans)), key=lambda j: (scores[j], -spans[j][0]['rank'], -spans[j][1]))
        item, start, end = spans[index]
        positions = item['spans']
        center = positions.index((start, end))
        # start with the ranked sentence, then try the previous and next sentences.
        left = right = center
        for neighbor in [center - 1, center + 1]:
            if neighbor < 0 or neighbor >= len(positions):
                continue
            a, b = min(left, neighbor), max(right, neighbor)
            candidate = item['full'][positions[a][0]:positions[b][1]]
            if len(tokenizer.encode(candidate, add_special_tokens=False).ids) <= 256:
                left, right = a, b
        excerpt = item['full'][positions[left][0]:positions[right][1]]
        ids = tokenizer.encode(excerpt, add_special_tokens=False).ids
        excerpt = tokenizer.decode(ids[:256])
        outputs.append(dict(example=example, selected_rank=item['rank'],
            paragraph_index=item['paragraph_index'], sentence_start=start,
            sentence_end=end, selected_context=excerpt))
    OUTPUT.mkdir(parents=True, exist_ok=True)
    for filename, rows in [('candidate-excerpts.json', list(exported.values())),
                           ('sentence-selection.json', outputs)]:
        (OUTPUT / filename).write_text(json.dumps(rows, indent=2))
    print(f'Exported {len(exported)} paragraphs and {len(outputs)} fixed selections.')


if __name__ == '__main__':
    main()
