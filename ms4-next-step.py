"""MS4 Extension 4: prompts for predicting the NEXT 10 words, after a first 10 are already written (CPU).

Only requests for 30 or 60 words are used. Each arm differs in what was written and whether we search again:
  own-once      the system's first 10 words, original passage (plain continuation)
  own-again     the same, but BM25 searches again
  author-once   the author's real first 10 words, original passage (a writer who corrects the suggestion)
  author-again  the same, but BM25 searches again
  author20-once the author's real first 20 words, original passage (one step later)

The new search follows FLARE (Jiang et al., 2023) and RepoCoder (Zhang et al., 2023): the query is the 10 words just written
plus a draft of the next 10, taken from the matching "once" run. Candidates are earlier paragraphs of the same paper,
and the passage size is the same (top 1, 256 tokens). The author arms use the author's text, so they are a best case.

    python ms4-next-step.py --split dev --arm own-once --output-dir runs/ms4-next-step
    python ms4-next-step.py --split dev --arm own-again --drafts <own-once predictions> --output-dir runs/ms4-next-step
"""
import argparse
import importlib.util
import json
from pathlib import Path

from common import read_jsonl, write_jsonl

HERE = Path(__file__).resolve().parent
spec = importlib.util.spec_from_file_location('retrieve', HERE / 'ms3-retrieve.py')
retrieve = importlib.util.module_from_spec(spec)
spec.loader.exec_module(retrieve)
ARMS = ['own-once', 'own-again', 'author-once', 'author-again', 'author20-once']
STEP = 10


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--split', choices=['dev', 'test'], required=True)
    parser.add_argument('--arm', choices=ARMS, required=True)
    parser.add_argument('--drafts', help='predictions of the matching "once" arm; needed for "again"')
    parser.add_argument('--output-dir', type=Path, required=True)
    parser.add_argument('--tokenizer', default=retrieve.QWEN)
    parser.add_argument('--max-input-tokens', type=int, default=2048)
    args = parser.parse_args()
    again = args.arm.endswith('again')
    if again != bool(args.drafts):
        parser.error('--drafts is needed for the "again" arms and only for them')
    from transformers import AutoTokenizer
    tokenizer = AutoTokenizer.from_pretrained(
        args.tokenizer, revision=retrieve.QWEN_REVISION if args.tokenizer == retrieve.QWEN else None)
    config = json.loads((HERE / 'ms3-config.json').read_text())
    saved = {r['example_id']: r['prediction'] for r in read_jsonl(HERE / f'results/ms4/{args.split}-ft-prefix-epoch-1-bm25-predictions.jsonl')}
    drafts = {r['example_id']: r['prediction'] for r in read_jsonl(args.drafts)} if again else {}
    done = 2 * STEP if args.arm.startswith('author20') else STEP
    prompts, steps = [], []
    for row in read_jsonl(HERE / f'data/processed/{args.split}.jsonl'):
        # the same requests in every arm
        if row['target_words'] <= STEP or len(saved[row['example_id']].split()) < 2 * STEP:
            continue
        source = saved[row['example_id']] if args.arm.startswith('own') else row['target']
        written = ' '.join(source.split()[:done])
        query = written + ' ' + drafts[row['example_id']] if again else row['prefix']
        text = row['prefix'].rstrip() + ' ' + written
        prompt = retrieve.prepare({**row, 'prefix': text, 'target_words': STEP},
                                  lambda _, texts: retrieve.bm25(query, texts, **config['bm25']),
                                  tokenizer, 1, config['context_tokens'], args.max_input_tokens)
        assert prompt['prefix'].endswith(text)
        prompts.append(prompt)
        steps.append({'example_id': row['example_id'], 'written': written, 'query': query, 'retrieved': prompt['retrieved'],
                      'passage': prompt['prefix'][:-len(text)].strip(),
                      'author_next': ' '.join(row['target'].split()[done:done + STEP])})
    write_jsonl(args.output_dir / f'{args.split}-{args.arm}-inputs.jsonl', prompts)
    write_jsonl(args.output_dir / f'{args.split}-{args.arm}-steps.jsonl', steps)
    print(args.split, args.arm, len(prompts), 'prompts')


if __name__ == '__main__':
    main()
