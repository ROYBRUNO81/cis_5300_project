"""Prepare retrieval prompts and passage records for the MS2 generator."""
import argparse
from collections import Counter
import hashlib
from importlib.metadata import version
import math
import random
import re

from common import digest, input_only, read_jsonl, write_json, write_jsonl

QWEN = 'Qwen/Qwen2.5-1.5B'
QWEN_REVISION = '8faed761d45a263340a0528343f099c05c9a4323'
E5 = 'intfloat/e5-small-v2'
E5_REVISION = 'ffb93f3bd4047442299a41ebb6fa998a38507c52'
RANDOM_SEED = 5300  # matches random_control_seed in ms3-config.json


def random_scores(query, passages, seed=RANDOM_SEED):
    """Random control: score each candidate with a reproducible random number.

    The top scorer is an arbitrary earlier paragraph of the same paper, so
    comparing against BM25 shows whether gains come from relevance or from
    any extra text. Seeding with the config seed plus a hash of the prefix
    gives each example its own fixed choice on every rerun.
    """
    digest_bytes = hashlib.sha256(f'{seed}:{query}'.encode()).digest()
    rng = random.Random(int.from_bytes(digest_bytes[:8], 'big'))
    return [rng.random() for _ in passages]


def tokens(text):
    return re.findall(r'[^\W_]+', text.casefold())


def bm25(query, passages, k1, b):
    counts = [Counter(tokens(text)) for text in passages]
    lengths = [sum(count.values()) for count in counts]
    average = sum(lengths) / len(lengths) or 1
    scores = [0.0] * len(counts)
    for term in sorted(set(tokens(query))):
        frequency = sum(term in count for count in counts)
        idf = math.log1p((len(counts) - frequency + 0.5) / (frequency + 0.5))
        for i, count in enumerate(counts):
            tf = count[term]
            if tf:
                scores[i] += idf * tf * (k1 + 1) / (tf + k1 * (1 - b + b * lengths[i] / average))
    return scores


def recency_relevance(scores, recency_weight):
    """Blend normalized ranks; passage scores arrive in paper order."""
    last = len(scores) - 1
    if last <= 0:
        return list(scores)
    order = sorted(range(len(scores)), key=lambda i: (-scores[i], -i))
    return _blend_ranks(order, recency_weight)


def _blend_ranks(order, recency_weight):
    last = len(order) - 1
    scores = [0.0] * len(order)
    for rank, index in enumerate(order):
        scores[index] = ((1 - recency_weight) * (last - rank) + recency_weight * index) / last
    return scores


class DenseRanker:
    def __init__(self, device):
        import torch
        from transformers import AutoModel, AutoTokenizer

        self.torch = torch
        self.device = device
        self.tokenizer = AutoTokenizer.from_pretrained(E5, revision=E5_REVISION)
        self.model = AutoModel.from_pretrained(E5, revision=E5_REVISION).to(device).eval()
        self.cache = {}

    def encode(self, texts):
        batch = self.tokenizer(texts, padding=True, truncation=True, max_length=512,
                               return_tensors='pt').to(self.device)
        with self.torch.inference_mode():
            hidden = self.model(**batch).last_hidden_state
            mask = batch['attention_mask'].unsqueeze(-1)
            pooled = (hidden * mask).sum(dim=1) / mask.sum(dim=1)
            return self.torch.nn.functional.normalize(pooled, dim=1).cpu()

    def __call__(self, query, passages):
        missing = list(dict.fromkeys(text for text in passages if text not in self.cache))
        for start in range(0, len(missing), 16):
            batch = missing[start:start + 16]
            vectors = self.encode(['passage: ' + text for text in batch])
            self.cache.update(zip(batch, vectors))
        query_vector = self.encode(['query: ' + query])[0]
        return (self.torch.stack([self.cache[text] for text in passages]) @ query_vector).tolist()


def sentence_window(query, text, size):
    """Choose a contiguous sentence window inside a selected paragraph."""
    sentences = re.split(r'(?<=[.!?])\s+(?=[A-Z0-9(])', text.strip())
    width = min(size, len(sentences))
    windows = [' '.join(sentences[i:i + width]) for i in range(len(sentences) - width + 1)]
    scores = bm25(query, windows, 1.2, 0.75)
    return windows[max(range(len(windows)), key=lambda i: scores[i])]


def prepare(row, rank, tokenizer, top_k, context_tokens, max_input_tokens, window_size=None):
    prefix = row['prefix']
    candidates = row['context']
    if any(p['paragraph_index'] < 0 or p['paragraph_index'] >= row['paragraph_index']
           for p in candidates):
        raise ValueError(f"{row['example_id']}: context includes a non-earlier paragraph")
    candidates = sorted((p for p in candidates if p['text'].strip()),
                        key=lambda p: p['paragraph_index'])

    def encode(text):
        return tokenizer.encode(text, add_special_tokens=False)

    picked = []
    context_ids = []
    output = input_only(row)
    if candidates:
        scores = rank(prefix, [p['text'] for p in candidates])
        # break score ties in favor of the closer paragraph.
        indexes = sorted(range(len(candidates)),
                         key=lambda i: (-scores[i], -candidates[i]['paragraph_index']))[:top_k]
        indexes.sort(key=lambda i: candidates[i]['paragraph_index'])
        budget = min(context_tokens, max(0, max_input_tokens - len(encode(prefix))))
        texts = [candidates[i]['text'] for i in indexes]
        if window_size is not None:
            texts = [sentence_window(prefix, text, window_size) for text in texts]
        passage_ids = [encode(text) for text in texts]
        # account for separators and token boundaries after joining the passages.
        for per_passage in range(budget // len(indexes), 0, -1):
            texts = [tokenizer.decode(ids[:per_passage], clean_up_tokenization_spaces=False)
                     for ids in passage_ids]
            context = '\n\n'.join(texts)
            ids = encode(context)
            prompt = context + '\n\n' + prefix
            if len(ids) <= budget and len(encode(prompt)) <= max_input_tokens:
                output['prefix'] = prompt
                context_ids = ids
                picked = [(candidates[i]['paragraph_index'], float(scores[i])) for i in indexes]
                break
    output['retrieved'] = [
        {'paragraph_index': index, 'score': score} for index, score in picked
    ]
    output['context_tokens'] = len(context_ids)
    return output


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--inputs', required=True)
    parser.add_argument('--output', required=True)
    parser.add_argument('--method', choices=['bm25', 'dense', 'recent', 'hybrid', 'random'], required=True)
    parser.add_argument('--top-k', type=int, default=1)
    parser.add_argument('--context-tokens', type=int, default=256)
    parser.add_argument('--max-input-tokens', type=int, default=2048)
    parser.add_argument('--k1', type=float, default=1.2)
    parser.add_argument('--b', type=float, default=0.75)
    parser.add_argument('--recency-weight', type=float, default=0.5)
    parser.add_argument('--window-size', type=int, choices=[1, 2, 3])
    parser.add_argument('--device', default='cpu', choices=['cpu', 'cuda', 'mps'])
    args = parser.parse_args()
    if min(args.top_k, args.context_tokens, args.max_input_tokens) < 1:
        parser.error('top-k and token budgets must be positive')
    if not math.isfinite(args.k1) or args.k1 < 0 or not 0 <= args.b <= 1:
        parser.error('k1 must be finite and nonnegative; b must be in [0, 1]')
    if not 0 <= args.recency_weight <= 1:
        parser.error('recency weight must be in [0, 1]')
    from transformers import AutoTokenizer

    tokenizer = AutoTokenizer.from_pretrained(QWEN, revision=QWEN_REVISION)
    if args.method == 'dense':
        rank = DenseRanker(args.device)
    else:
        def rank(query, texts):
            if args.method == 'recent':
                return list(range(len(texts)))
            if args.method == 'random':
                return random_scores(query, texts)
            scores = bm25(query, texts, args.k1, args.b)
            if args.method == 'hybrid':
                return recency_relevance(scores, args.recency_weight)
            return scores
    rows = [prepare(row, rank, tokenizer, args.top_k, args.context_tokens, args.max_input_tokens, args.window_size)
            for row in read_jsonl(args.inputs)]
    write_jsonl(args.output, rows)
    write_json(args.output + '.retrieval.json',
               {**vars(args), 'n': len(rows), 'input_sha256': digest(args.inputs),
                'output_sha256': digest(args.output), 'script_sha256': digest(__file__),
                'qwen_tokenizer_revision': QWEN_REVISION,
                'dense_model': E5 if args.method == 'dense' else None,
                'dense_revision': E5_REVISION if args.method == 'dense' else None,
                'versions': {name: version(name) for name in ('torch', 'transformers', 'tokenizers')}})


if __name__ == '__main__':
    main()
