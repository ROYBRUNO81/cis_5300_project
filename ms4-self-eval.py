"""MS4 Extension 4: ask a model whether a suggestion is acceptable, P(True) (GPU).

Follows Kadavath et al. (2022), arXiv 2207.05221, section 4: show the prompt and a proposed answer, ask
"(A) True / (B) False", and read the probability of A. They found that a few examples are needed for good
calibration, and that showing the model some of its own samples helps, though less for long answers. Both are
tested here: `p_true` (4 examples) and `p_true_samples` (4 examples, 5 samples each).

The 4 examples are dev suggestions with AI labels, never from the same paper as the question.

    python ms4-self-eval.py --split test --model .models/qwen --output test-self-eval.jsonl
"""
import argparse
import csv
import os
from pathlib import Path
import random

os.environ['TOKENIZERS_PARALLELISM'] = 'false'
import torch
from transformers import AutoModelForCausalLM, AutoTokenizer

from common import read_jsonl, write_jsonl


def load(split):
    name = {'train': 'ai-train-1182.csv', 'train-extra': 'ai-train-extra-2400.csv'}.get(split, f'ai-{split}-150.csv')
    with open(f'results/ms4-labels/{name}', encoding='utf-8-sig') as file:
        rows = {r['example_id']: r for r in csv.DictReader(file)}
    if Path(f'results/ms4-lowconf/{split}-samples.jsonl').exists():
        for r in read_jsonl(f'results/ms4-lowconf/{split}-samples.jsonl'):
            rows[r['example_id']]['samples'] = [s['text'] for s in r['samples']][:5]
    return list(rows.values())


def block(row, samples, answer=None):
    ideas = ''.join(f'- {s}\n' for s in row['samples']) if samples else ''
    return (f"Earlier in the paper: {row['retrieved_passage'].strip()}\n\nParagraph so far: {row['prefix'].strip()}\n\n"
            + (f'Some possible continuations:\n{ideas}\n' if samples else '')
            + f"Proposed continuation: {row['model_continuation'].strip()}\n\n"
            'Could the author keep the proposed continuation with only small wording edits?\n (A) True\n (B) False\n'
            'The answer is: (' + (f'{answer})\n\n---\n\n' if answer else ''))


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--split', choices=['train', 'train-extra', 'dev', 'test'], required=True)
    parser.add_argument('--model', required=True)
    parser.add_argument('--revision')
    parser.add_argument('--nf4', action='store_true', help='4-bit loading for the 7B evaluator')
    parser.add_argument('--output', required=True)
    parser.add_argument('--limit', type=int)
    parser.add_argument('--hidden', help='also save hidden states at the answer position (no-samples prompt) to this .npz, for a trained probe')
    parser.add_argument('--cut', type=int, help='judge only the first CUT words of longer suggestions (and samples)')
    args = parser.parse_args()
    if Path(args.output).exists():
        print('already done:', args.output)
        return
    device = 'cuda' if torch.cuda.is_available() else 'cpu'
    tokenizer = AutoTokenizer.from_pretrained(args.model, revision=args.revision)
    options = {}
    if args.nf4:
        from transformers import BitsAndBytesConfig
        options['quantization_config'] = BitsAndBytesConfig(load_in_4bit=True, bnb_4bit_quant_type='nf4',
                                                            bnb_4bit_compute_dtype=torch.float16)
    model = AutoModelForCausalLM.from_pretrained(args.model, revision=args.revision, device_map={'': device},
                                                 dtype=torch.float16 if device == 'cuda' else torch.float32, **options).eval()
    choice = [tokenizer.encode(x, add_special_tokens=False) for x in 'AB']
    assert all(len(c) == 1 for c in choice)
    paper = lambda r: r['example_id'].rsplit(':', 1)[0]
    # short targets keep the four examples small
    pool = [r for r in load('dev') if int(r['target_words']) <= 30]
    random.Random(5300).shuffle(pool)
    questions = load(args.split)
    if args.cut:
        first = lambda text: ' '.join(text.split()[:args.cut])
        questions = [{**r, 'model_continuation': first(r['model_continuation']), 'samples': [first(s) for s in r['samples']]}
                     for r in questions if int(r['target_words']) > args.cut]
    output, hidden = [], []
    model_layers = model.config.num_hidden_layers
    layers = sorted({model_layers // 2, (3 * model_layers) // 4, model_layers})
    for n, row in enumerate(questions[:args.limit], 1):
        pick = lambda label: [r for r in pool if r['acceptable'] == label and paper(r) != paper(row)][:2]
        shots = [r for pair in zip(pick('1'), pick('0')) for r in pair]
        result = {'example_id': row['example_id']}
        for name, samples in (('p_true', False), ('p_true_samples', True)):
            if samples and 'samples' not in row:
                continue
            prompt = ''.join(block(r, samples, 'A' if r['acceptable'] == '1' else 'B') for r in shots) + block(row, samples)
            ids = tokenizer(prompt, return_tensors='pt', add_special_tokens=False).input_ids.to(device)
            with torch.inference_mode():
                out = model(ids, logits_to_keep=1, output_hidden_states=bool(args.hidden and not samples))
                logits = out.logits[0, -1].float()
            if args.hidden and not samples:
                states = out.hidden_states
                hidden.append(torch.stack([states[i][0, -1] for i in layers]).float().cpu().numpy())
            result[name] = float(logits[[choice[0][0], choice[1][0]]].softmax(-1)[0])
            result[name + '_mass'] = float(logits.softmax(-1)[[choice[0][0], choice[1][0]]].sum())
        output.append(result)
        if n % 25 == 0:
            print(n, 'done', flush=True)
    write_jsonl(args.output, output)
    if args.hidden:
        import numpy as np
        np.savez_compressed(args.hidden, ids=np.array([r['example_id'] for r in output]), layers=np.array(layers), states=np.stack(hidden))


if __name__ == '__main__':
    main()
