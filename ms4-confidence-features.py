"""Extension 2: per-suggestion confidence signals (GPU).

For each (prompt, suggestion) pair this writes one JSON row with:
  (i)   token probability: mean / min / last-quartile log-prob and mean entropy of the
        suggestion tokens under the generator, teacher-forced on the exact prompt;
  (ii)  NLI evidence: entailment / contradiction probability of "prefix tail + suggestion"
        given the retrieved passage and given the prefix (DeBERTa-v3 NLI, max over premises);
  (iv)  P(True) self-evaluation (Kadavath et al., 2022): the same generator is asked whether
        the proposed continuation is what the paper says next, P(Yes)/(P(Yes)+P(No)), few-shot;
  plus surface features used by the learned predictor (iii) in ms4-confidence-eval.py:
        lengths, digits/citations, numbers absent from the prompt, copy rate from the passage,
        repetition.

    python ms4-confidence-features.py --prompts runs/ms4/dev-bm25-inputs.jsonl \
        --gold data/processed/dev.jsonl --predictions results/ms3-utility/dev-bm25-predictions.jsonl \
        --model .models/qwen --output results/ms4-confidence/dev-features.jsonl
The gold file is used only for the prefix and paper id; targets are never read here.
"""
import argparse
import math
import os
import re

os.environ['TOKENIZERS_PARALLELISM'] = 'false'

import torch
from transformers import AutoModelForCausalLM, AutoModelForSequenceClassification, AutoTokenizer

from common import read_jsonl, write_jsonl

NLI_MODEL = 'MoritzLaurer/DeBERTa-v3-base-mnli-fever-anli'
NUMBER = re.compile(r'\d+(?:\.\d+)?%?')
CITATION = re.compile(r'\[\d+(?:[,–-]\s*\d+)*\]|\(\w[^()]*?\d{4}[a-z]?\)')
WORD = re.compile(r"[A-Za-z0-9]+(?:[-'][A-Za-z0-9]+)*")

# Few-shot P(True) demonstrations written by us from TRAINING-style text (not dev/test).
PTRUE_SHOTS = [
    ('We evaluate on ImageNet-1k and report top-1 accuracy. Our model reaches', '84.2% top-1 accuracy, outperforming the strongest baseline by 1.3 points.', 'Yes'),
    ('We evaluate on ImageNet-1k and report top-1 accuracy. Our model reaches', 'the the the model model accuracy accuracy of of the', 'No'),
    ('Transformers rely on self-attention, whose cost grows quadratically with', 'the sequence length, which limits their use on long documents.', 'Yes'),
    ('Transformers rely on self-attention, whose cost grows quadratically with', 'the number of convolutional filters in each residual block of the CNN.', 'No'),
]


def split_prompt(prompt, prefix):
    assert prompt.endswith(prefix)
    return prompt[:-len(prefix)].strip()


def tail(text, words=40):
    return ' '.join(text.split()[-words:])


@torch.inference_mode()
def token_features(model, tokenizer, prompt, suggestion, max_tokens, device):
    prompt_ids = tokenizer.encode(prompt, add_special_tokens=False)
    target_ids = tokenizer.encode(' ' + suggestion, add_special_tokens=False)
    prompt_ids = prompt_ids[-(max_tokens - len(target_ids)):]
    ids = torch.tensor([prompt_ids + target_ids], device=device)
    logits = model(ids).logits[0, len(prompt_ids) - 1:-1].float()
    log_probs = logits.log_softmax(-1)
    chosen = log_probs.gather(1, torch.tensor(target_ids, device=device)[:, None])[:, 0]
    entropy = -(log_probs.exp() * log_probs).sum(-1)
    quarter = max(1, len(target_ids) // 4)
    return {'tok_mean_logprob': chosen.mean().item(), 'tok_min_logprob': chosen.min().item(),
            'tok_last_quarter_logprob': chosen[-quarter:].mean().item(),
            'tok_mean_entropy': entropy.mean().item(), 'tok_count': len(target_ids)}


@torch.inference_mode()
def p_true(model, tokenizer, prefix, suggestion, device, yes_id, no_id):
    def block(p, s, answer=''):
        return (f'Paper text: ...{tail(p, 60)}\nProposed next words: {s}\n'
                f'Is the proposed continuation what the paper most likely says next? Answer: {answer}')
    shots = '\n\n'.join(block(p, s, a) for p, s, a in PTRUE_SHOTS)
    text = shots + '\n\n' + block(prefix, suggestion).rstrip()
    ids = tokenizer(text, return_tensors='pt', add_special_tokens=False).to(device)
    logits = model(**ids).logits[0, -1].float()
    pair = torch.stack([logits[yes_id], logits[no_id]]).softmax(0)
    return pair[0].item()


@torch.inference_mode()
def nli(model, tokenizer, premise, hypothesis, device):
    if not premise.strip():
        return None, None
    batch = tokenizer(premise, hypothesis, truncation='only_first', max_length=512,
                      return_tensors='pt').to(device)
    probs = model(**batch).logits.float().softmax(-1)[0]
    labels = {v.lower(): k for k, v in model.config.id2label.items()}
    return probs[labels['entailment']].item(), probs[labels['contradiction']].item()


def surface(prefix, passage, suggestion, target_words):
    words = suggestion.split()
    tokens = [w.lower() for w in WORD.findall(suggestion)]
    seen = set(NUMBER.findall(prefix + ' ' + passage))
    numbers = NUMBER.findall(suggestion)
    passage_tokens = {w.lower() for w in WORD.findall(passage)}
    prefix_tokens = {w.lower() for w in WORD.findall(prefix)}
    bigrams = list(zip(tokens, tokens[1:]))
    return {
        'target_words': target_words, 'prediction_words': len(words),
        'short': float(len(words) < target_words),
        'numbers': len(numbers), 'novel_numbers': sum(n not in seen for n in numbers),
        'citations': len(CITATION.findall(suggestion)),
        'passage_copy_rate': (sum(t in passage_tokens for t in tokens) / len(tokens)) if tokens else 0.0,
        'prefix_copy_rate': (sum(t in prefix_tokens for t in tokens) / len(tokens)) if tokens else 0.0,
        'distinct2': (len(set(bigrams)) / len(bigrams)) if bigrams else 1.0,
        'has_passage': float(bool(passage)),
    }


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--prompts', required=True, help='generation inputs (prefix = full prompt)')
    parser.add_argument('--gold', required=True, help='split file; only prefix is read')
    parser.add_argument('--predictions', required=True)
    parser.add_argument('--output', required=True)
    parser.add_argument('--model', default='Qwen/Qwen2.5-1.5B')
    parser.add_argument('--nli-model', default=NLI_MODEL)
    parser.add_argument('--max-tokens', type=int, default=2048)
    parser.add_argument('--device', default='cuda')
    args = parser.parse_args()

    prompts = {r['example_id']: r for r in read_jsonl(args.prompts)}
    gold = {r['example_id']: r for r in read_jsonl(args.gold)}
    predictions = read_jsonl(args.predictions)
    tokenizer = AutoTokenizer.from_pretrained(args.model)
    dtype = torch.float16 if args.device == 'cuda' else torch.float32
    model = AutoModelForCausalLM.from_pretrained(args.model, dtype=dtype, device_map={'': args.device}).eval()
    yes_id = tokenizer.encode(' Yes', add_special_tokens=False)[0]
    no_id = tokenizer.encode(' No', add_special_tokens=False)[0]
    nli_tokenizer = AutoTokenizer.from_pretrained(args.nli_model)
    nli_model = AutoModelForSequenceClassification.from_pretrained(args.nli_model).to(args.device).eval()

    rows = []
    for index, prediction in enumerate(predictions):
        eid = prediction['example_id']
        prefix = gold[eid]['prefix']
        prompt = prompts[eid]['prefix']
        passage = split_prompt(prompt, prefix)
        suggestion = prediction['prediction']
        row = {'example_id': eid, 'paper_id': gold[eid]['paper_id'], 'domain': gold[eid]['domain'],
               'saved_mean_prob': prediction.get('confidence')}
        row.update(surface(prefix, passage, suggestion, int(gold[eid]['target_words'])))
        if suggestion:
            row.update(token_features(model, tokenizer, prompt, suggestion, args.max_tokens, args.device))
            row['p_true'] = p_true(model, tokenizer, prefix, suggestion, args.device, yes_id, no_id)
            hypothesis = tail(prefix, 25) + ' ' + suggestion
            e_pass, c_pass = nli(nli_model, nli_tokenizer, passage, hypothesis, args.device)
            e_pre, c_pre = nli(nli_model, nli_tokenizer, prefix, hypothesis, args.device)
            row.update({'nli_entail_passage': e_pass, 'nli_contra_passage': c_pass,
                        'nli_entail_prefix': e_pre, 'nli_contra_prefix': c_pre,
                        'nli_entail_max': max(x for x in (e_pass, e_pre) if x is not None),
                        'nli_contra_max': max(x for x in (c_pass, c_pre) if x is not None)})
        rows.append(row)
        if (index + 1) % 25 == 0:
            print(f'{index + 1}/{len(predictions)}', flush=True)
    write_jsonl(args.output, rows)


if __name__ == '__main__':
    main()
