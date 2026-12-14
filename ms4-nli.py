"""MS4 Extension 4: NLI evidence check (GPU or CPU).

Does the text the generator saw support its suggestion? A suggestion starts mid-sentence, so the hypothesis is the
unfinished last sentence of the prefix plus the suggestion. The evidence is the retrieved passage and the rest of
the prefix, scored separately. We keep the strongest entailment and the strongest contradiction.

    python ms4-nli.py --split test --output test-nli.jsonl
"""
import argparse
import csv
import os
from pathlib import Path
import re

os.environ['TOKENIZERS_PARALLELISM'] = 'false'
import torch
from transformers import AutoModelForSequenceClassification, AutoTokenizer

from common import write_jsonl

MODEL, REVISION = 'cross-encoder/nli-deberta-v3-base', '6c749ce3425cd33b46d187e45b92bbf96ee12ec7'


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--split', choices=['dev', 'test'], required=True)
    parser.add_argument('--output', required=True)
    parser.add_argument('--limit', type=int)
    args = parser.parse_args()
    if Path(args.output).exists():
        print('already done:', args.output)
        return
    device = 'cuda' if torch.cuda.is_available() else 'cpu'
    tokenizer = AutoTokenizer.from_pretrained(MODEL, revision=REVISION)
    model = AutoModelForSequenceClassification.from_pretrained(MODEL, revision=REVISION, dtype=torch.float32).to(device).eval()
    label = {v.lower(): int(k) for k, v in model.config.id2label.items()}
    with open(f'results/ms4-labels/ai-{args.split}-150.csv', encoding='utf-8-sig') as file:
        rows = list(csv.DictReader(file))[:args.limit]
    output = []
    for row in rows:
        sentences = re.split(r'(?<=[.!?])\s+(?=[A-Z0-9(\[])', row['prefix'].strip())
        # if the prefix ends with a full sentence, the suggestion starts a new one
        started = '' if re.search(r'[.!?]$', sentences[-1]) else sentences.pop()
        hypothesis = f"{started} {row['model_continuation']}".strip()
        evidence = [t for t in (row['retrieved_passage'].strip(), ' '.join(sentences).strip()) if t]
        result = {'example_id': row['example_id'], 'entailment': 0.0, 'contradiction': 0.0}
        if evidence:
            batch = tokenizer(evidence, [hypothesis] * len(evidence), return_tensors='pt', padding=True,
                              truncation='longest_first', max_length=512).to(device)
            with torch.inference_mode():
                p = model(**batch).logits.softmax(-1)
            for name in ('entailment', 'contradiction'):
                result[name] = float(p[:, label[name]].max())
        output.append(result)
    write_jsonl(args.output, output)
    print(args.split, len(output), 'mean entailment', sum(r['entailment'] for r in output) / len(output))


if __name__ == '__main__':
    main()
