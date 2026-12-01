"""Add text-aware MiniLM scores to the teacher-supervised pairwise ranker."""
import argparse
import hashlib
import json
import os
from pathlib import Path
import runpy
from statistics import mean

os.environ.setdefault('USE_TF', '0')
os.environ.setdefault('USE_FLAX', '0')
from common import digest, input_only, read_jsonl, write_json, write_jsonl

ROOT = Path(__file__).resolve().parent
utility = runpy.run_path(str(ROOT / 'ms3-utility.py'))
pairwise = runpy.run_path(str(ROOT / 'ms3-pairwise.py'))
retrieval = utility['retrieval']
MODEL = 'cross-encoder/ms-marco-MiniLM-L6-v2'
REVISION = '233902d25c440f23af6f7d6e94d2946bac0bee0a'
FEATURES = utility['FEATURES'] + pairwise['CONTENT_FEATURES'] + ('cross_encoder_logit', 'has_context')


class CrossEncoder:
    def __init__(self, device):
        import torch
        from transformers import AutoModelForSequenceClassification, AutoTokenizer

        self.torch = torch
        self.device = device
        self.tokenizer = AutoTokenizer.from_pretrained(MODEL, revision=REVISION)
        self.model = AutoModelForSequenceClassification.from_pretrained(
            MODEL, revision=REVISION).to(device).eval()

    def __call__(self, prefix, passages):
        if not passages:
            return []
        inputs = self.tokenizer([prefix] * len(passages), passages, max_length=512,
                                truncation=True, padding=True, return_tensors='pt').to(self.device)
        with self.torch.inference_mode():
            return self.model(**inputs).logits.flatten().cpu().tolist()


def featurize(row, options, encoder):
    prefix = row['prefix']
    passages = [option['prompt'][:-(len(prefix) + 2)] for option in options]
    logits = encoder(prefix, passages)
    context = [p['text'] for p in row['context'] if p['paragraph_index'] < row['paragraph_index']]
    features = [{**option, 'x': option['features']
                 + pairwise['content_features'](prefix, passage, context) + [logit, 1.0]}
                for option, passage, logit in zip(options, passages, logits)]
    features.append({'paragraph_index': None, 'prompt': prefix,
                     'x': [0.0] * len(FEATURES), 'bm25_top1': False})
    return features


def training_options(row, label, tokenizer):
    if row['paper_id'] != label['paper_id']:
        raise ValueError('Teacher label paper mismatch')
    passages = {p['paragraph_index']: p for p in row['context']}
    options = []
    for candidate in label['candidates']:
        index = candidate['paragraph_index']
        prepared = retrieval['prepare']({**input_only(row), 'context': [passages[index]],
                                          'paragraph_index': row['paragraph_index']},
                                         lambda q, p: [0], tokenizer, 1, 256, 2048)
        if not prepared['retrieved']:
            raise ValueError(f"Could not reconstruct candidate {index} for {row['example_id']}")
        options.append({**candidate, 'prompt': prepared['prefix']})
    return options


def cross_validate(examples):
    papers = sorted({paper for _, paper, _ in examples}, key=lambda p: hashlib.sha256(p.encode()).digest())
    folds = {paper: i % 5 for i, paper in enumerate(papers)}
    results = []
    for fold in range(5):
        fitted = pairwise['fit']([cs for _, p, cs in examples if folds[p] != fold])
        for example_id, paper, options in examples:
            if folds[paper] != fold:
                continue
            bm25 = next(c for c in options if c['bm25_top1'])
            chosen = pairwise['choose'](fitted, options)
            raw = max((c for c in options if c['paragraph_index'] is not None), key=lambda c: c['x'][-2])
            results.append({'example_id': example_id, 'paper_id': paper, 'bm25': bm25['utility'],
                            'cross_encoder_raw': raw['utility'], 'calibrated': chosen['utility'],
                            'oracle': max(c['utility'] for c in options),
                            'selected_paragraph': chosen['paragraph_index']})
    keys = ('bm25', 'cross_encoder_raw', 'calibrated', 'oracle')
    averages = {k: mean(r[k] for r in results) for k in keys}
    return {'mean_utility': averages, 'beats_bm25': averages['calibrated'] > averages['bm25'],
            'rows': results}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('stage', choices=['train', 'apply'])
    parser.add_argument('--inputs', required=True)
    parser.add_argument('--model-file', required=True)
    parser.add_argument('--output', required=True)
    parser.add_argument('--labels')
    parser.add_argument('--device', choices=['cpu', 'cuda'], default='cuda')
    args = parser.parse_args()
    if args.stage == 'train' and not args.labels:
        parser.error('train requires --labels')
    from transformers import AutoTokenizer

    tokenizer = AutoTokenizer.from_pretrained(retrieval['QWEN'], revision=retrieval['QWEN_REVISION'])
    encoder = CrossEncoder(args.device)
    rows = {r['example_id']: r for r in read_jsonl(args.inputs)}
    if args.stage == 'train':
        examples = []
        for label in read_jsonl(args.labels):
            row = rows[label['example_id']]
            options = featurize(row, training_options(row, label, tokenizer), encoder)
            options[-1]['utility'] = 0.0
            examples.append((row['example_id'], row['paper_id'], options))
        cv = cross_validate(examples)
        write_json(args.output, cv)
        model = pairwise['fit']([cs for _, _, cs in examples])
        write_json(args.model_file, {**model, 'features': list(FEATURES),
                                     'training_paper_ids': sorted({p for _, p, _ in examples}),
                                     'labels_sha256': digest(args.labels),
                                     'cross_encoder_revision': REVISION,
                                     'beats_bm25': cv['beats_bm25']})
        print(cv['mean_utility'])
    else:
        model = json.loads(Path(args.model_file).read_text())
        if not model['beats_bm25']:
            parser.error('reranker did not pass its held-out teacher utility gate')
        if model['features'] != list(FEATURES) or model['cross_encoder_revision'] != REVISION:
            parser.error('incompatible ranker')
        if set(model['training_paper_ids']) & {r['paper_id'] for r in rows.values()}:
            parser.error('input overlaps ranker training papers')
        dense = retrieval['DenseRanker'](args.device)
        outputs = []
        for row in rows.values():
            options = utility['candidates'](row, dense, tokenizer)
            chosen = pairwise['choose'](model, featurize(row, options, encoder))
            outputs.append({**input_only(row), 'prefix': chosen['prompt'],
                            'selected_paragraph': chosen['paragraph_index']})
        write_jsonl(args.output, outputs)
        print(f"Retrieved on {sum(r['selected_paragraph'] is not None for r in outputs)}/{len(outputs)}")


if __name__ == '__main__':
    main()
