"""MS4 Extension 2b: hidden-state features for a linear quality probe (GPU).

Teacher-forces each (prompt, suggestion) pair through the generator and saves, for a few
layers, (a) the hidden state of the last prompt token and (b) the mean hidden state over
the suggestion tokens. Linear probes on such states are the recent alternative to
output-probability confidence (Semantic Entropy Probes, Kossen et al. 2024; token-level
hallucination probes, arXiv 2509.03531). The probe itself is fit in ms4-lowconf-eval.py.

    python ms4-probe-features.py --prompts runs/ms4/train-bm25-inputs.jsonl \
        --predictions results/ms4-confidence/train-bm25-predictions.jsonl \
        --model .models/qwen --output runs/ms4-lowconf/train-probe.npz
"""
import argparse
import os

os.environ['TOKENIZERS_PARALLELISM'] = 'false'

import numpy as np
import torch
from transformers import AutoModelForCausalLM, AutoTokenizer

from common import read_jsonl


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--prompts', required=True)
    parser.add_argument('--predictions', required=True)
    parser.add_argument('--model', required=True)
    parser.add_argument('--adapter')
    parser.add_argument('--layers', default='8,14,20,28')
    parser.add_argument('--max-tokens', type=int, default=2048)
    parser.add_argument('--output', required=True)
    args = parser.parse_args()
    layers = [int(x) for x in args.layers.split(',')]
    device = 'cuda' if torch.cuda.is_available() else 'cpu'
    tokenizer = AutoTokenizer.from_pretrained(args.model)
    model = AutoModelForCausalLM.from_pretrained(args.model, dtype=torch.float16 if device == 'cuda' else torch.float32,
                                                 device_map={'': device}, attn_implementation='sdpa')
    if args.adapter:
        from peft import PeftModel
        model = PeftModel.from_pretrained(model, args.adapter).merge_and_unload()
    model.eval()
    prompts = {row['example_id']: row['prefix'] for row in read_jsonl(args.prompts)}
    ids, features = [], []
    for n, row in enumerate(read_jsonl(args.predictions), 1):
        prompt_ids = tokenizer.encode(prompts[row['example_id']], add_special_tokens=False)
        target_ids = tokenizer.encode(' ' + row['prediction'], add_special_tokens=False) or [tokenizer.eos_token_id]
        prompt_ids = prompt_ids[-(args.max_tokens - len(target_ids)):]
        with torch.inference_mode():
            hidden = model(torch.tensor([prompt_ids + target_ids], device=device),
                           output_hidden_states=True).hidden_states
        p = len(prompt_ids)
        vector = []
        for layer in layers:
            h = hidden[layer][0].float()
            vector += [h[p - 1].cpu().numpy(), h[p:].mean(0).cpu().numpy()]
        ids.append(row['example_id'])
        features.append(np.concatenate(vector).astype(np.float32))
        if n % 100 == 0:
            print(f'{n} done', flush=True)
    np.savez_compressed(args.output, ids=np.array(ids), x=np.stack(features),
                        layers=np.array(layers), hidden=hidden[0].shape[-1])
    print('saved', args.output, np.stack(features).shape)


if __name__ == '__main__':
    main()
