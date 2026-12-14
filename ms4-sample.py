"""MS4 Extension 2b: draw N sampled continuations per prompt (GPU).

The samples are used in two ways (ms4-lowconf-eval.py):
  * consistency confidence: how much the greedy suggestion agrees with the samples
    (sampling-consistency / MBR-style confidence, e.g. CoCoA, NeurIPS 2025);
  * MBR selection: among greedy + samples, choose the candidate with the highest mean
    ROUGE-L to the others (minimum Bayes risk decoding).

Stopping and trimming follow strong-baseline.py exactly (word budget, then trim to the
target word count). Each example uses seed (seed + index), so a resumed run gives the
same samples. Per-sample confidence is the mean probability of the kept tokens under the
untempered model (raw logits), so it is on the same scale as the greedy confidence.

    python ms4-sample.py --inputs runs/ms4/dev-bm25-inputs.jsonl --output dev-samples.jsonl \
        --model .models/qwen --adapter runs/ms4/ft-prefix/epoch-1 --n 8 --temperature 0.7
"""
import argparse
import hashlib
import json
import math
import os
from pathlib import Path
import time

os.environ['USE_TF'] = '0'
os.environ['TOKENIZERS_PARALLELISM'] = 'false'

import torch
from transformers import AutoModelForCausalLM, AutoTokenizer, StoppingCriteria, StoppingCriteriaList

from common import digest, input_only, mean, read_jsonl, write_json, write_jsonl


class WordBudgetBatch(StoppingCriteria):
    """Per-sequence version of strong-baseline.WordBudget."""

    def __init__(self, tokenizer, prefix_tokens, words):
        self.tokenizer, self.prefix_tokens, self.words = tokenizer, prefix_tokens, words

    def __call__(self, input_ids, scores, **kwargs):
        done = [len(self.tokenizer.decode(row[self.prefix_tokens:].tolist(), skip_special_tokens=True).split()) > self.words
                for row in input_ids]
        return torch.tensor(done, dtype=torch.bool, device=input_ids.device)


def trim_to_words(text, words):
    import re
    matches = list(re.finditer(r'\S+', text))
    if not matches:
        return '', 0
    end = matches[min(words, len(matches)) - 1].end()
    return text[:end].strip(), end


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--inputs', required=True)
    parser.add_argument('--output', required=True)
    parser.add_argument('--model', required=True)
    parser.add_argument('--adapter')
    parser.add_argument('--n', type=int, default=8)
    parser.add_argument('--temperature', type=float, default=0.7)
    parser.add_argument('--top-p', type=float, default=0.95)
    parser.add_argument('--max-input-tokens', type=int, default=2048)
    parser.add_argument('--max-new-tokens', type=int, default=256)
    parser.add_argument('--seed', type=int, default=5300)
    args = parser.parse_args()
    rows = [input_only(row) for row in read_jsonl(args.inputs)]
    device = 'cuda' if torch.cuda.is_available() else 'cpu'
    dtype = torch.float16 if device == 'cuda' else torch.float32
    tokenizer = AutoTokenizer.from_pretrained(args.model)
    tokenizer.truncation_side = 'left'
    model = AutoModelForCausalLM.from_pretrained(args.model, dtype=dtype, low_cpu_mem_usage=True,
                                                 device_map={'': device}, attn_implementation='sdpa')
    if args.adapter:
        from peft import PeftModel
        model = PeftModel.from_pretrained(model, args.adapter).merge_and_unload()
    model.eval().requires_grad_(False)
    config = {'n': args.n, 'temperature': args.temperature, 'top_p': args.top_p, 'seed': args.seed,
              'max_input_tokens': args.max_input_tokens, 'max_new_tokens': args.max_new_tokens,
              'inputs_sha256': digest(args.inputs), 'script_sha256': digest(__file__),
              'adapter_sha256': digest(str(Path(args.adapter) / 'adapter_model.safetensors')) if args.adapter else None}
    run_id = hashlib.sha256(json.dumps(config, sort_keys=True).encode()).hexdigest()
    done = []
    if Path(args.output).exists():
        done = read_jsonl(args.output)
        if any(row['run_id'] != run_id for row in done):
            raise ValueError('existing samples come from a different configuration')
    finished = {row['example_id'] for row in done}
    started = time.perf_counter()
    for index, row in enumerate(rows):
        if row['example_id'] in finished:
            continue
        begin = time.perf_counter()
        torch.manual_seed(args.seed + index)
        encoded = tokenizer(row['prefix'], return_tensors='pt', truncation=True,
                            max_length=args.max_input_tokens, add_special_tokens=False).to(device)
        prefix_tokens = encoded['input_ids'].shape[1]
        with torch.inference_mode():
            output = model.generate(**encoded, do_sample=True, temperature=args.temperature, top_p=args.top_p,
                                    top_k=0, num_return_sequences=args.n, max_new_tokens=args.max_new_tokens,
                                    return_dict_in_generate=True, output_logits=True,
                                    pad_token_id=tokenizer.eos_token_id,
                                    stopping_criteria=StoppingCriteriaList([WordBudgetBatch(tokenizer, prefix_tokens, row['target_words'])]))
        samples = []
        for s in range(args.n):
            generated = output.sequences[s, prefix_tokens:].tolist()
            # drop padding added after this sequence finished
            while generated and generated[-1] == tokenizer.eos_token_id:
                generated.pop()
            decoded = tokenizer.decode(generated, skip_special_tokens=True)
            text, characters = trim_to_words(decoded, row['target_words'])
            kept = 0
            if text:
                for end in range(1, len(generated) + 1):
                    if len(tokenizer.decode(generated[:end], skip_special_tokens=True)) >= characters:
                        kept = end
                        break
            logp = [output.logits[i][s].float().log_softmax(-1)[generated[i]].item() for i in range(kept)]
            samples.append({'text': text, 'confidence': mean([math.exp(v) for v in logp]),
                            'mean_log_probability': mean(logp) if logp else None})
        done.append({'example_id': row['example_id'], 'samples': samples, 'run_id': run_id,
                     'elapsed_seconds': time.perf_counter() - begin})
        write_jsonl(args.output, done)
        print(f"{len(done)}/{len(rows)} {row['example_id']} {time.perf_counter() - begin:.1f}s", flush=True)
        del output
    write_json(args.output + '.run.json', {**config, 'run_id': run_id, 'n_examples': len(done),
               'wall_seconds_this_invocation': time.perf_counter() - started})


if __name__ == '__main__':
    main()
