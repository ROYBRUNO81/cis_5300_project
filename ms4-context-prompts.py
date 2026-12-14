"""MS4 Extension 3: build prompts that give the generator different context (CPU).

All conditions use earlier paragraphs of the same paper only.
  none       prefix only
  bm25       BM25 top 1, 256 tokens (the selected system)
  random1    one random earlier paragraph, 256 tokens (control for bm25; also the swap test)
  top3       BM25 top 3, up to 256 tokens each
  neighbors  BM25 top 1 plus the paragraphs just before and after it, up to 256 tokens each
  random3    three random paragraphs, up to 256 tokens each (control for the larger budget)
  oracle     the paragraph that contains most of the author's next content words, 256 tokens.
             It uses the answer, so it is an upper bound on one-passage retrieval, not a system.

    python ms4-context-prompts.py --inputs data/processed/dev.jsonl --output-dir runs/ms4-context/dev
"""
import argparse
import importlib.util
import json
from pathlib import Path
import re

from common import digest, read_jsonl, write_json, write_jsonl

spec = importlib.util.spec_from_file_location('retrieve', Path(__file__).with_name('ms3-retrieve.py'))
retrieve = importlib.util.module_from_spec(spec)
spec.loader.exec_module(retrieve)
STOP = set('''a an the of in on at to for from by with and or but if then than that this these those is are was were be
been being as it its we our they their which who what when where how there here also such into over under between each
both more most other some any all have has had using used use via per et al not no can may will'''.split())


def content(text):
    return {w for w in re.findall(r'[a-z][a-z0-9-]+|\d+(?:\.\d+)?', text.lower()) if w not in STOP}


def rankers(target, k1, b):
    def bm25(query, texts):
        return retrieve.bm25(query, texts, k1, b)

    def neighbors(query, texts):
        scores = bm25(query, texts)
        best = max(range(len(texts)), key=lambda i: (scores[i], i))  # same tie rule as bm25: the closer paragraph
        return [2.0 if i == best else 1.0 if abs(i - best) == 1 else 0.0 for i in range(len(texts))]

    def oracle(query, texts):
        # words the prefix already has are not new information
        new = content(target) - content(query)
        overlap, scores = [len(new & content(t)) for t in texts], bm25(query, texts)
        top = max(scores) or 1
        return [o + 0.5 * s / top for o, s in zip(overlap, scores)]  # BM25 only breaks ties

    return {'bm25': (bm25, 1), 'random1': (retrieve.random_scores, 1), 'top3': (bm25, 3),
            'neighbors': (neighbors, 3), 'random3': (retrieve.random_scores, 3), 'oracle': (oracle, 1)}


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--inputs', required=True)
    parser.add_argument('--output-dir', type=Path, required=True)
    parser.add_argument('--max-input-tokens', type=int, default=2048)
    args = parser.parse_args()
    from transformers import AutoTokenizer
    tokenizer = AutoTokenizer.from_pretrained(retrieve.QWEN, revision=retrieve.QWEN_REVISION)
    config = json.loads(Path(__file__).with_name('ms3-config.json').read_text())
    args.output_dir.mkdir(parents=True, exist_ok=True)
    gold = read_jsonl(args.inputs)
    out = {'none': [{**retrieve.input_only(r), 'retrieved': [], 'context_tokens': 0} for r in gold]}
    for row in gold:
        for name, (rank, k) in rankers(row['target'], **config['bm25']).items():
            k = min(k, sum(1 for p in row['context'] if p['text'].strip())) or 1
            if name == 'neighbors':  # two passages when the best one is first or last
                texts = [p['text'] for p in sorted(row['context'], key=lambda p: p['paragraph_index']) if p['text'].strip()]
                k = sum(s > 0 for s in rank(row['prefix'], texts)) or 1
            out.setdefault(name, []).append(retrieve.prepare(
                row, rank, tokenizer, k, config['context_tokens'] * k, args.max_input_tokens))
    for name, rows in out.items():
        path = args.output_dir / f'{name}-inputs.jsonl'
        write_jsonl(path, rows)
        print(f"{name:10} n={len(rows)} mean context tokens {sum(r['context_tokens'] for r in rows) / len(rows):.0f}")
    write_json(args.output_dir / 'prompts.json', {'input_sha256': digest(args.inputs), 'script_sha256': digest(__file__),
               'prompts_sha256': {n: digest(args.output_dir / f'{n}-inputs.jsonl') for n in out}})


if __name__ == '__main__':
    main()
