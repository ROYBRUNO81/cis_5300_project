"""MS4 Extension 3: greedy context-aware decoding (GPU).

Shi et al. (2023), arXiv 2305.14739: choose each token from (1 + alpha) * logits(passage + prefix)
- alpha * logits(prefix), so tokens that the passage makes more likely get more weight.
Stopping and trimming match strong-baseline.py. With --alpha 0 the output equals ordinary greedy decoding.

    python ms4-cad.py --inputs bm25-inputs.jsonl --without none-inputs.jsonl --output cad.jsonl \
        --model .models/qwen --adapter <dir> --alpha 0.5
"""
import argparse
import hashlib
import json
import os
from pathlib import Path
import re

os.environ['TOKENIZERS_PARALLELISM'] = 'false'
import torch
from transformers import AutoModelForCausalLM, AutoTokenizer

from common import digest, mean, read_jsonl, write_json, write_jsonl


def main():
    parser = argparse.ArgumentParser()
    for name in ('inputs', 'without', 'output', 'model'):
        parser.add_argument('--' + name, required=True)
    parser.add_argument('--adapter')
    parser.add_argument('--alpha', type=float, default=0.5)
    parser.add_argument('--max-input-tokens', type=int, default=2048)
    parser.add_argument('--max-new-tokens', type=int, default=256)
    parser.add_argument('--limit', type=int)
    args = parser.parse_args()
    device = 'cuda' if torch.cuda.is_available() else 'cpu'
    tokenizer = AutoTokenizer.from_pretrained(args.model)
    model = AutoModelForCausalLM.from_pretrained(args.model, dtype=torch.float16 if device == 'cuda' else torch.float32,
                                                 device_map={'': device}, attn_implementation='sdpa')
    if args.adapter:
        from peft import PeftModel
        model = PeftModel.from_pretrained(model, args.adapter).merge_and_unload()
    model.eval()
    config = {'alpha': args.alpha, 'inputs_sha256': digest(args.inputs), 'without_sha256': digest(args.without),
              'script_sha256': digest(__file__),
              'adapter_sha256': digest(str(Path(args.adapter) / 'adapter_model.safetensors')) if args.adapter else None}
    run_id = hashlib.sha256(json.dumps(config, sort_keys=True).encode()).hexdigest()
    done = read_jsonl(args.output) if Path(args.output).exists() else []
    if any(r['run_id'] != run_id for r in done):
        raise ValueError('existing output comes from a different configuration')
    finished = {r['example_id'] for r in done}
    without = {r['example_id']: r['prefix'] for r in read_jsonl(args.without)}
    stop = model.generation_config.eos_token_id
    stop = set(stop if isinstance(stop, list) else [stop]) | {tokenizer.eos_token_id}

    def encode(text):
        ids = tokenizer.encode(text, add_special_tokens=False)[-args.max_input_tokens:]
        return torch.tensor([ids], device=device)

    for row in read_jsonl(args.inputs)[:args.limit]:
        if row['example_id'] in finished:
            continue
        texts = [row['prefix'], without[row['example_id']]]
        feed, cache, generated, probabilities = [encode(t) for t in texts], [None, None], [], []
        with torch.inference_mode():
            for _ in range(args.max_new_tokens):
                logits = []
                for i in (0, 1):
                    out = model(feed[i], past_key_values=cache[i], use_cache=True, logits_to_keep=1)
                    cache[i] = out.past_key_values
                    logits.append(out.logits[0, -1].float())
                token = int(((1 + args.alpha) * logits[0] - args.alpha * logits[1]).argmax())
                if token in stop:
                    break
                generated.append(token)
                probabilities.append(float(logits[0].softmax(-1)[token]))
                if len(tokenizer.decode(generated, skip_special_tokens=True).split()) > row['target_words']:
                    break
                feed = [torch.tensor([[token]], device=device)] * 2
        text = tokenizer.decode(generated, skip_special_tokens=True)
        ends = [m.end() for m in re.finditer(r'\S+', text)]
        done.append({'example_id': row['example_id'], 'confidence': mean(probabilities) if probabilities else 0.0,
                     'prediction': text[:ends[min(row['target_words'], len(ends)) - 1]].strip() if ends else '',
                     'system': f'cad-{args.alpha}', 'run_id': run_id})
        write_jsonl(args.output, done)
        print(f"{len(done)} {row['example_id']}", flush=True)
    write_json(args.output + '.run.json', {**config, 'run_id': run_id, 'n': len(done)})


if __name__ == '__main__':
    main()
