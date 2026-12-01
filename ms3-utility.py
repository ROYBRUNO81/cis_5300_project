"""Learn passage utility from frozen Qwen likelihood on training papers."""
import argparse
import os
from pathlib import Path
import runpy

os.environ.setdefault('USE_TF', '0')
os.environ.setdefault('USE_FLAX', '0')

from common import digest, input_only, read_jsonl, write_json, write_jsonl

retrieval = runpy.run_path(str(Path(__file__).with_name('ms3-retrieve.py')))
FEATURES = ('bm25_rank', 'dense_rank', 'recency', 'bm25_score', 'dense_score', 'context_fraction')


def candidates(row, dense, tokenizer):
    passages = sorted((p for p in row['context'] if p['text'].strip()),
                      key=lambda p: p['paragraph_index'])
    if any(not 0 <= p['paragraph_index'] < row['paragraph_index'] for p in passages):
        raise ValueError(f"Invalid context for {row['example_id']}")
    if not passages:
        return []
    texts = [p['text'] for p in passages]
    sparse_scores = retrieval['bm25'](row['prefix'], texts, 1.2, 0.75)
    dense_scores = dense(row['prefix'], texts)
    sparse_order = sorted(range(len(texts)), key=lambda i: (-sparse_scores[i], -i))
    dense_order = sorted(range(len(texts)), key=lambda i: (-dense_scores[i], -i))
    sparse_rank = {i: 1 / (r + 1) for r, i in enumerate(sparse_order)}
    dense_rank = {i: 1 / (r + 1) for r, i in enumerate(dense_order)}
    shortlist = list(dict.fromkeys(sparse_order[:3] + dense_order[:3]))
    results = []
    for i in shortlist:
        passage = passages[i]
        prepared = retrieval['prepare']({**input_only(row), 'context': [passage],
                                         'paragraph_index': row['paragraph_index']},
                                        lambda q, texts: [0], tokenizer, 1, 256, 2048)
        if not prepared['retrieved']:
            continue
        results.append({'paragraph_index': passage['paragraph_index'], 'prompt': prepared['prefix'],
                        'features': [sparse_rank[i], dense_rank[i], i / max(1, len(texts) - 1),
                                     sparse_scores[i], dense_scores[i], prepared['context_tokens'] / 256],
                        'bm25_top1': i == sparse_order[0]})
    return results


class Teacher:
    def __init__(self, tokenizer, device):
        import torch
        from transformers import AutoModelForCausalLM
        self.torch = torch
        self.tokenizer = tokenizer
        self.device = device
        self.model = AutoModelForCausalLM.from_pretrained(
            retrieval['QWEN'], revision=retrieval['QWEN_REVISION'],
            dtype=torch.float16 if device == 'cuda' else torch.float32,
            device_map={'': device}, attn_implementation='sdpa',
        ).eval().requires_grad_(False)

    def score(self, prompt, target_ids):
        # use identical target tokens for every candidate, including no context.
        prefix_ids = self.tokenizer.encode(prompt, add_special_tokens=False)[-2048:]
        if not prefix_ids or not target_ids:
            raise ValueError('Prompt and target must tokenize to nonempty sequences')
        torch = self.torch
        inputs = torch.tensor([prefix_ids + target_ids], device=self.device)
        n = len(target_ids)
        with torch.inference_mode():
            logits = self.model(input_ids=inputs, use_cache=False, logits_to_keep=n + 1).logits
            targets = inputs[:, -n:]
            log_probs = logits[:, :-1].float().log_softmax(dim=-1)
            return log_probs.gather(-1, targets.unsqueeze(-1)).mean().item()


def fit(features, utility):
    import numpy as np
    x, y = np.asarray(features, dtype=float), np.asarray(utility, dtype=float)
    center, scale = x.mean(axis=0), x.std(axis=0)
    scale[scale == 0] = 1
    design = (x - center) / scale
    weights = np.linalg.solve(design.T @ design + np.eye(x.shape[1]), design.T @ (y - y.mean()))
    return {'features': list(FEATURES), 'center': center.tolist(), 'scale': scale.tolist(),
            'weights': weights.tolist(), 'intercept': float(y.mean())}


def predict(model, features):
    return model['intercept'] + sum(
        w * (x - mean) / scale
        for x, mean, scale, w in zip(features, model['center'], model['scale'], model['weights'])
    )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('stage', choices=['train', 'apply'])
    parser.add_argument('--inputs', required=True)
    parser.add_argument('--model-file', required=True)
    parser.add_argument('--output', required=True)
    parser.add_argument('--device', choices=['cpu', 'cuda'], default='cuda')
    parser.add_argument('--margin', type=float, default=0)
    args = parser.parse_args()
    from transformers import AutoTokenizer
    import json

    rows = read_jsonl(args.inputs)
    tokenizer = AutoTokenizer.from_pretrained(retrieval['QWEN'], revision=retrieval['QWEN_REVISION'])
    model_path = Path(args.model_file)
    if args.stage == 'train':
        teacher = Teacher(tokenizer, args.device)
    else:
        model = json.loads(model_path.read_text())
        if set(model['training_paper_ids']) & {row['paper_id'] for row in rows}:
            parser.error('apply inputs overlap training papers')
        if model['features'] != list(FEATURES):
            parser.error('incompatible ranker features')
    dense = retrieval['DenseRanker'](args.device)
    outputs = []
    features, utility = [], []
    for i, row in enumerate(rows, 1):
        options = candidates(row, dense, tokenizer)
        record = input_only(row)
        if args.stage == 'train':
            target_ids = tokenizer.encode(' ' + row['target'].lstrip(), add_special_tokens=False)
            baseline = teacher.score(row['prefix'], target_ids)
            for option in options:
                option['utility'] = teacher.score(option['prompt'], target_ids) - baseline
                features.append(option['features'])
                utility.append(option['utility'])
            outputs.append({'example_id': row['example_id'], 'paper_id': row['paper_id'],
                            'candidates': [{k: v for k, v in option.items() if k != 'prompt'}
                                           for option in options]})
        else:
            for option in options:
                option['predicted_utility'] = predict(model, option['features'])
            winner = max(options, key=lambda option: option['predicted_utility'], default=None)
            if winner is not None and winner['predicted_utility'] > args.margin:
                record['prefix'] = winner['prompt']
                record['selected_paragraph'] = winner['paragraph_index']
            else:
                record['selected_paragraph'] = None
            record['best_predicted_utility'] = winner['predicted_utility'] if winner else None
            outputs.append(record)
        if i % 10 == 0 or i == len(rows):
            print(f'{args.stage}: {i}/{len(rows)}', flush=True)
    write_jsonl(args.output, outputs)
    if args.stage == 'train':
        model = fit(features, utility)
        write_json(args.model_file, {**model, 'training_sha256': digest(args.inputs),
                                     'training_paper_ids': sorted({row['paper_id'] for row in rows}),
                                     'qwen_revision': retrieval['QWEN_REVISION'],
                                     'dense_revision': retrieval['E5_REVISION']})
        best = [max([0] + [p['utility'] for p in row['candidates']]) for row in outputs]
        sparse = [next((p['utility'] for p in row['candidates'] if p['bm25_top1']), 0)
                  for row in outputs]
        print(f'Training diagnostic: best candidate gain={sum(best)/len(best):.4f}; '
              f'BM25 gain={sum(sparse)/len(sparse):.4f}; no context wins={best.count(0)}/{len(best)}')
    else:
        print(f"Retrieved on {sum(row['selected_paragraph'] is not None for row in outputs)}/{len(rows)}")


if __name__ == '__main__':
    main()
