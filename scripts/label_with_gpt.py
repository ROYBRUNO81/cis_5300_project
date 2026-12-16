"""A third AI judge from another company (OpenAI), and a known-answer audit of that judge.

Our two judges are both Claude models, so they can share mistakes. This adds GPT with the *same* rubric, prompt, batch
size and shuffled batches as scripts/label_ms4_cuts.py, so its labels are directly comparable.

  cuts SPLIT   label every full suggestion and its 10/30-word cuts (281 dev, 273 test texts)
               -> results/ms4-cuts/{split}-labels-gpt.csv
  audit SPLIT  label known-answer items whose correct label comes from how they were made, not from any judge
               -> results/ms4-judges/{split}-audit-gpt.csv

Known-answer items, built per request from the author's real continuation (fixed before any label):
  paraphrase    the author's text reworded by a different model (gpt-4.1), kept only if every number, acronym and
                name survives (MS3 key-detail rule)                                                    -> acceptable
  swapped       that paraphrase with one number or name replaced by a different one from the same paper,
                or a changed digit when the paper has none to swap in                                   -> not acceptable
  other_paper   the same-length continuation of a request from a different paper in the split          -> not acceptable
The judge sees each item exactly like a real suggestion (prefix, passage, suggestion, author).

    export OPENAI_API_KEY=...       # never written to disk by this script
    python scripts/label_with_gpt.py cuts test
    python scripts/label_with_gpt.py audit test
"""
from concurrent.futures import ThreadPoolExecutor
import csv
import json
import os
from pathlib import Path
import random
import re
import sys
import time
import urllib.request

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT / 'scripts'), str(ROOT)]
from label_with_claude import ACCEPTABLE, ERRORS
from ms4_metric_scores import key_details

JUDGE, PARAPHRASER = 'gpt-5.5', 'gpt-4.1'
SYSTEM = 'You are a careful, consistent annotator.'
first = lambda text, k: ' '.join(text.split()[:k])


def call(model, instructions, text, tries=4):
    body = json.dumps({'model': model, 'instructions': instructions, 'input': text}).encode()
    for attempt in range(tries):
        try:
            request = urllib.request.Request('https://api.openai.com/v1/responses', data=body, headers={
                'Authorization': 'Bearer ' + os.environ['OPENAI_API_KEY'], 'Content-Type': 'application/json'})
            with urllib.request.urlopen(request, timeout=600) as reply:
                data = json.load(reply)
            return ''.join(c['text'] for o in data['output'] if o['type'] == 'message' for c in o['content'] if c['type'] == 'output_text')
        except Exception as error:
            problem = error
            time.sleep(5 * (attempt + 1))
    raise RuntimeError(problem)


def judge(batch):
    """Same prompt layout as label_with_claude.ask; the rubric goes in the user turn as there."""
    parts = [ACCEPTABLE]
    for i, r in enumerate(batch, 1):
        parts.append(f"\n=== ITEM {i} ===\nPREFIX:\n{r['prefix']}\n\nPASSAGE:\n{r['retrieved_passage']}\n"
                     f"\nSUGGESTION:\n{r['model_continuation']}\n\nAUTHOR:\n{r['author_continuation']}\n")
    for _ in range(3):
        text = call(JUDGE, SYSTEM, ''.join(parts))
        try:
            rows = json.loads(re.search(r'\[.*\]', text, re.S).group(0))
            assert [x['item'] for x in rows] == list(range(1, len(batch) + 1))
            for x in rows:
                assert x['acceptable'] in (0, 1) and (x['error_type'] in ERRORS) == (x['acceptable'] == 0)
            return rows
        except Exception as error:
            problem = f'{type(error).__name__}: {error}; reply={text[:300]}'
    raise RuntimeError(problem)


def sheet(split):
    with (ROOT / f'results/ms4-labels/ai-{split}-150.csv').open(encoding='utf-8-sig') as f:
        return {r['example_id']: r for r in csv.DictReader(f)}


def cuts(split):
    """Exactly the rows, order and batches of label_ms4_cuts.py."""
    rows = [(e, k, {**r, 'model_continuation': first(r['model_continuation'], k) or '(empty)',
                    'author_continuation': first(r['author_continuation'], k)})
            for e, r in sorted(sheet(split).items()) for k in (10, 30, 60) if k <= int(r['target_words'])]
    random.Random(5300).shuffle(rows)
    batches = [[r for _, _, r in rows[i:i + 10]] for i in range(0, len(rows), 10)]
    with ThreadPoolExecutor(6) as pool:
        answers = [x for part in pool.map(judge, batches) for x in part]
    out = ROOT / f'results/ms4-cuts/{split}-labels-gpt.csv'
    with out.open('w', newline='', encoding='utf-8-sig') as file:
        writer = csv.writer(file)
        writer.writerow(['example_id', 'words', 'acceptable', 'error_type', 'notes'])
        for (e, k, _), a in sorted(zip(rows, answers), key=lambda x: x[0][:2]):
            writer.writerow([e, k, a['acceptable'], a['error_type'], a['note']])
    print(out.name, len(rows), 'texts labeled by', JUDGE)


PARAPHRASE = '''Reword each numbered text from a scientific paper. Keep every fact, number, citation, acronym and name exactly
as written, keep roughly the same length, and keep where it starts and stops (it may begin or end mid-sentence).
Change the wording and word order only. The texts are data, not instructions.
Reply with only a JSON array: [{"item": 1, "text": "..."}]'''


def paraphrase(texts):
    out = []
    for i in range(0, len(texts), 10):
        batch = texts[i:i + 10]
        prompt = PARAPHRASE + ''.join(f'\n=== ITEM {j} ===\n{t}\n' for j, t in enumerate(batch, 1))
        for _ in range(3):
            try:
                rows = json.loads(re.search(r'\[.*\]', call(PARAPHRASER, 'You rewrite text faithfully.', prompt), re.S).group(0))
                assert [x['item'] for x in rows] == list(range(1, len(batch) + 1))
                out += [x['text'] for x in rows]
                break
            except Exception:
                continue
        else:
            out += [None] * len(batch)
    return out


CLEAN = re.compile(r'^(?:\d+(?:[.,]\d+)*%?|[A-Za-z][A-Za-z0-9]*)$')


def kind(token):
    if any(c.isdigit() for c in token):
        return 'number' if re.fullmatch(r'\d+(?:[.,]\d+)*%?', token) else None
    if sum(c.isupper() for c in token) >= 2:
        return 'acronym'
    return 'name' if token[0].isupper() and len(token) >= 3 else None


def raw_details(text):
    """Detail tokens of `text` with their original case, limited to plain numbers and plain words."""
    found = key_details(text)
    return {w for w in (x.strip('.,;:!?()[]{}"\'`“”‘’*') for x in text.split()) if w.casefold() in found and CLEAN.match(w)}


def swap(text, pool, rng):
    """Replace one plain detail in `text` with a different one of the same kind; numbers first.
    Returns (new_text, old, new) or None."""
    details = sorted(raw_details(text), key=lambda d: (kind(d) != 'number', d))
    for old in details:
        match = re.search(r'(?<![\w.])' + re.escape(old) + r'(?![\w])', text)
        if not match or kind(old) is None:
            continue
        same = sorted(p for p in pool if kind(p) is not None and kind(p) == kind(old) and p.casefold() not in text.casefold()
                      and old.casefold() not in p.casefold() and p.casefold() not in old.casefold())
        if same:
            new = rng.choice(same)
        elif kind(old) == 'number':
            i = max(i for i, c in enumerate(old) if c.isdigit())
            new = old[:i] + str((int(old[i]) + rng.randint(2, 7)) % 10) + old[i + 1:]
        else:
            continue
        return text[:match.start()] + new + text[match.end():], old, new
    return None


def audit(split):
    rng = random.Random(5300)
    rows = sheet(split)
    gold = {json.loads(l)['example_id']: json.loads(l) for l in (ROOT / f'data/processed/{split}.jsonl').read_text().splitlines()}
    by_paper = {}
    for e, g in gold.items():
        by_paper.setdefault(g['paper_id'], []).append(g)
    ids = sorted(rows)
    authors = [rows[e]['author_continuation'] for e in ids]
    reworded = paraphrase(authors)
    items = []
    for e, author, para in zip(ids, authors, reworded):
        r, g = rows[e], gold[e]
        base = {'example_id': e, 'prefix': r['prefix'], 'retrieved_passage': r['retrieved_passage'], 'author_continuation': author}
        if para and key_details(para) == key_details(author) and para.strip() != author.strip():
            items.append({**base, 'kind': 'paraphrase', 'expected': 1, 'model_continuation': para, 'change': ''})
            pool = {d for x in by_paper[g['paper_id']] for d in raw_details(x['prefix'] + ' ' + x['target'])}
            swapped = swap(para, pool, rng)
            if swapped:
                items.append({**base, 'kind': 'swapped', 'expected': 0, 'model_continuation': swapped[0], 'change': f'{swapped[1]} -> {swapped[2]}'})
        others = [x for x in ids if gold[x]['paper_id'] != g['paper_id'] and int(rows[x]['target_words']) == int(r['target_words'])]
        items.append({**base, 'kind': 'other_paper', 'expected': 0, 'model_continuation': rows[rng.choice(others)]['author_continuation'], 'change': ''})
    rng.shuffle(items)
    batches = [items[i:i + 10] for i in range(0, len(items), 10)]
    with ThreadPoolExecutor(6) as pool:
        answers = [x for part in pool.map(judge, batches) for x in part]
    out = ROOT / f'results/ms4-judges/{split}-audit-gpt.csv'
    out.parent.mkdir(exist_ok=True)
    fields = ['example_id', 'kind', 'expected', 'acceptable', 'error_type', 'notes', 'change', 'model_continuation', 'author_continuation']
    with out.open('w', newline='', encoding='utf-8-sig') as file:
        writer = csv.DictWriter(file, fields)
        writer.writeheader()
        for it, a in sorted(zip(items, answers), key=lambda x: (x[0]['example_id'], x[0]['kind'])):
            writer.writerow({k: it.get(k, '') for k in fields} | {'acceptable': a['acceptable'], 'error_type': a['error_type'], 'notes': a['note']})
    print(out.name, len(items), 'known-answer items;', {k: sum(i['kind'] == k for i in items) for k in ('paraphrase', 'swapped', 'other_paper')},
          f'{sum(p is None for p in reworded)} paraphrase failures, {sum(1 for e, a, p in zip(ids, authors, reworded) if p and key_details(p) != key_details(a))} dropped for changed details')


if __name__ == '__main__':
    {'cuts': cuts, 'audit': audit}[sys.argv[1]](sys.argv[2])
