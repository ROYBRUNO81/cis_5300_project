"""MS4 Extension 4: does the generator use the retrieved passage? (GPU)

For our suggestion and for the author's text, teacher-force the tokens and save:
  logp[condition]   mean log-probability with the BM25 passage, no passage, or a random passage.
                    This is the causal test: if removing or swapping the passage changes nothing, it wasn't used.
  attention_passage per layer (mean over heads and generated tokens), the share of attention on the passage.
  lookback          per layer, passage / (passage + already generated text), as in Lookback Lens (arXiv 2407.07071).
The first prompt token is left out of both attention measures because models put a large, uninformative share
of attention on it. `uniform` is the share that equal attention to every token would give.

    python ms4-passage-use.py --prompts runs/ms4-context/dev --gold data/processed/dev.jsonl \
        --predictions results/ms4/dev-ft-prefix-epoch-1-bm25-predictions.jsonl \
        --model .models/qwen --adapter <dir> --output dev-passage-use.jsonl
"""
import argparse
import os
from pathlib import Path

os.environ['TOKENIZERS_PARALLELISM'] = 'false'
import torch
from transformers import AutoModelForCausalLM, AutoTokenizer

from common import read_jsonl, write_jsonl


def main():
    parser = argparse.ArgumentParser()
    for name in ('prompts', 'gold', 'predictions', 'model', 'output'):
        parser.add_argument('--' + name, required=True)
    parser.add_argument('--adapter')
    parser.add_argument('--limit', type=int)
    args = parser.parse_args()
    if Path(args.output).exists():
        print('already done:', args.output)
        return
    device = 'cuda' if torch.cuda.is_available() else 'cpu'
    tokenizer = AutoTokenizer.from_pretrained(args.model)
    # float32: attention in float16 can overflow, and the 1.5B model fits easily
    model = AutoModelForCausalLM.from_pretrained(args.model, dtype=torch.float32, device_map={'': device},
                                                 attn_implementation='eager')
    if args.adapter:
        from peft import PeftModel
        model = PeftModel.from_pretrained(model, args.adapter).merge_and_unload()
    model.eval()
    prompts = {c: {r['example_id']: r['prefix'] for r in read_jsonl(Path(args.prompts) / f'{c}-inputs.jsonl')}
               for c in ('bm25', 'none', 'random1')}
    predictions = {r['example_id']: r['prediction'] for r in read_jsonl(args.predictions)}
    output = []
    for n, row in enumerate(read_jsonl(args.gold)[:args.limit], 1):
        e = row['example_id']
        result = {'example_id': e}
        for name, text in (('suggestion', predictions[e]), ('author', row['target'])):
            target = tokenizer.encode(' ' + text.strip(), add_special_tokens=False)
            if not text.strip():
                result[name] = None
                continue
            record = {'logp': {}}
            for condition, lookup in prompts.items():
                encoded = tokenizer(lookup[e], add_special_tokens=False, return_offsets_mapping=True)
                ids, p = encoded['input_ids'], len(encoded['input_ids'])
                with torch.inference_mode():
                    out = model(torch.tensor([ids + target], device=device), output_attentions=condition == 'bm25')
                logp = out.logits[0, p - 1:-1].log_softmax(-1)
                record['logp'][condition] = float(logp[range(len(target)), target].mean())
                if condition != 'bm25' or len(lookup[e]) == len(prompts['none'][e]):
                    continue
                end = len(lookup[e]) - len(prompts['none'][e]) - 2  # passage + blank line + prefix
                m = sum(start < end for start, _ in encoded['offset_mapping'])  # passage tokens, from position 0
                keep = p + len(target) - 1
                # rows: the positions that predict each target token
                share, lookback = [], []
                for layer in out.attentions:
                    a = layer[0].mean(0)[p - 1:keep]
                    passage, generated, total = a[:, 1:m].sum(1), a[:, p:].sum(1), a[:, 1:].sum(1)
                    share.append(float((passage / total).mean()))
                    lookback.append(float((passage / (passage + generated)).mean()))
                # number of visible tokens grows by one per generated token
                uniform = sum((m - 1) / (p - 1 + i) for i in range(len(target))) / len(target)
                record.update(attention_passage=share, lookback=lookback, uniform=uniform, passage_tokens=m)
                del out
            result[name] = record
        output.append(result)
        if n % 25 == 0:
            print(n, 'done', flush=True)
    write_jsonl(args.output, output)


if __name__ == '__main__':
    main()
