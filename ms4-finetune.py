"""LoRA fine-tuning of Qwen2.5-1.5B Base for paragraph continuation.

Retrieval-aware fine-tuning in the spirit of RA-DIT (Lin et al., 2024):
the model is trained on the exact prompt format used at inference
(BM25 passage + blank line + paragraph prefix) and learns to emit the
author's next words. Loss is computed on target tokens only.
With --prefix-only-fraction p, a random p of examples are shown without
the retrieved passage, so one adapter serves both conditions and learns
not to over-rely on context (cf. RAFT distractor training).

Inputs:
  --prompts  JSONL from ms3-retrieve.py (example_id, prefix = full prompt)
  --gold     JSONL with the same example_ids and their target / prefix
Only TRAINING papers may be passed here; the script refuses dev/test IDs.

    python ms4-finetune.py --prompts runs/ms4/train-bm25-inputs.jsonl \
        --gold data/ms4/train-augmented.jsonl --output runs/ms4/lora-bm25 \
        --model .models/qwen --epochs 2
Then generate with:  strong-baseline.py --adapter runs/ms4/lora-bm25 ...
"""
import argparse
from importlib.metadata import version
import json
import math
import os
from pathlib import Path
import random
import time

os.environ['TOKENIZERS_PARALLELISM'] = 'false'

import torch
from peft import LoraConfig, get_peft_model
from transformers import AutoModelForCausalLM, AutoTokenizer, get_cosine_schedule_with_warmup, set_seed

from common import digest, read_jsonl, write_json


def build_examples(prompts, gold, prefix_only_fraction, rng):
    by_id = {row['example_id']: row for row in gold}
    examples = []
    for row in prompts:
        source = by_id[row['example_id']]
        prompt = source['prefix'] if rng.random() < prefix_only_fraction else row['prefix']
        examples.append((prompt, ' ' + source['target']))
    return examples


def encode(tokenizer, prompt, target, max_tokens):
    prompt_ids = tokenizer.encode(prompt, add_special_tokens=False)
    target_ids = tokenizer.encode(target, add_special_tokens=False)
    prompt_ids = prompt_ids[-(max_tokens - len(target_ids)):]  # truncate on the left like inference
    ids = prompt_ids + target_ids
    labels = [-100] * len(prompt_ids) + target_ids
    return ids, labels


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--prompts', required=True)
    parser.add_argument('--gold', required=True)
    parser.add_argument('--output', required=True)
    parser.add_argument('--model', default='Qwen/Qwen2.5-1.5B')
    parser.add_argument('--revision')
    parser.add_argument('--epochs', type=float, default=2)
    parser.add_argument('--lr', type=float, default=2e-4)
    parser.add_argument('--rank', type=int, default=16)
    parser.add_argument('--alpha', type=int, default=32)
    parser.add_argument('--dropout', type=float, default=0.05)
    parser.add_argument('--batch-tokens', type=int, default=8192, help='approx. tokens per optimizer step')
    parser.add_argument('--micro-batch', type=int, default=4)
    parser.add_argument('--max-tokens', type=int, default=768,
                        help='prompt is truncated on the left (passage side) to fit')
    parser.add_argument('--prefix-only-fraction', type=float, default=0.0)
    parser.add_argument('--seed', type=int, default=5300)
    parser.add_argument('--save-every-epoch', action='store_true')
    parser.add_argument('--stop-after-epoch', type=int,
                        help='save epoch-N and a resumable checkpoint, then exit; re-run to continue')
    parser.add_argument('--checkpoint-every', type=int, default=20, help='optimizer steps between resumable checkpoints')
    args = parser.parse_args()

    set_seed(args.seed)
    rng = random.Random(args.seed)
    gold = read_jsonl(args.gold)
    prompts = read_jsonl(args.prompts)
    for split in ['dev', 'test']:
        path = Path('data/processed') / f'{split}.jsonl'
        if path.exists():
            held_out = {row['paper_id'] for row in read_jsonl(path)}
            if held_out & {row['paper_id'] for row in prompts}:
                raise ValueError(f'{split} papers found in training prompts')
    examples = build_examples(prompts, gold, args.prefix_only_fraction, rng)

    tokenizer = AutoTokenizer.from_pretrained(args.model, revision=args.revision)
    tokenizer.pad_token = tokenizer.pad_token or tokenizer.eos_token
    encoded = [encode(tokenizer, p, t, args.max_tokens) for p, t in examples]
    bf16 = torch.cuda.is_available() and torch.cuda.is_bf16_supported()
    # T4 has no bf16: keep frozen weights in fp16 and train with fp16 autocast + loss scaling
    # (peft keeps the LoRA weights in fp32). fp32 on a T4 is ~4x slower.
    device = 'cuda' if torch.cuda.is_available() else 'cpu'  # cpu only for smoke tests
    dtype = torch.bfloat16 if bf16 else (torch.float16 if device == 'cuda' else torch.float32)
    scaler = torch.amp.GradScaler(device, enabled=dtype == torch.float16)
    model = AutoModelForCausalLM.from_pretrained(args.model, revision=args.revision, dtype=dtype,
                                                 attn_implementation='sdpa', device_map={'': device})
    model.gradient_checkpointing_enable()
    model.enable_input_require_grads()
    model = get_peft_model(model, LoraConfig(
        r=args.rank, lora_alpha=args.alpha, lora_dropout=args.dropout, task_type='CAUSAL_LM',
        target_modules=['q_proj', 'k_proj', 'v_proj', 'o_proj', 'gate_proj', 'up_proj', 'down_proj']))
    model.print_trainable_parameters()

    mean_tokens = sum(len(ids) for ids, _ in encoded) / len(encoded)
    accumulation = max(1, round(args.batch_tokens / (mean_tokens * args.micro_batch)))
    steps_per_epoch = math.ceil(len(encoded) / (args.micro_batch * accumulation))
    total_steps = math.ceil(steps_per_epoch * args.epochs)
    optimizer = torch.optim.AdamW([p for p in model.parameters() if p.requires_grad],
                                  lr=args.lr, weight_decay=0.0)
    scheduler = get_cosine_schedule_with_warmup(optimizer, max(1, total_steps // 20), total_steps)
    print(f'{len(encoded)} examples, {mean_tokens:.0f} mean tokens, accumulation {accumulation}, '
          f'{total_steps} optimizer steps', flush=True)

    log, step, started = [], 0, time.perf_counter()
    checkpoint = Path(args.output) / 'checkpoint'
    if (checkpoint / 'state.pt').exists():  # resume after a Colab disconnect
        from peft import set_peft_model_state_dict
        from safetensors.torch import load_file
        set_peft_model_state_dict(model, load_file(checkpoint / 'adapter_model.safetensors'))
        state = torch.load(checkpoint / 'state.pt', weights_only=False)
        optimizer.load_state_dict(state['optimizer']); scheduler.load_state_dict(state['scheduler'])
        scaler.load_state_dict(state['scaler']); step, log = state['step'], state['log']
        print(f'resumed from step {step}', flush=True)
    resume_step = step
    inner = model.base_model.model  # Qwen2ForCausalLM with LoRA layers
    model.train()
    epoch, done = 0, 0
    while done < total_steps:
        order = list(range(len(encoded)))
        rng.shuffle(order)
        # sort by length inside shuffled pools so each micro-batch has little padding.
        pool = args.micro_batch * 64
        order = [i for k in range(0, len(order), pool)
                 for i in sorted(order[k:k + pool], key=lambda i: len(encoded[i][0]))]
        batches = [order[i:i + args.micro_batch] for i in range(0, len(order), args.micro_batch)]
        rng.shuffle(batches)
        running, count = 0.0, 0
        for index, batch in enumerate(batches):
            boundary = (index + 1) % accumulation == 0 or index + 1 == len(batches)
            if done < resume_step:  # replay the data order without computing
                if boundary:
                    done += 1
                    if done >= total_steps:
                        break
                continue
            width = max(len(encoded[i][0]) for i in batch)
            ids = torch.full((len(batch), width), tokenizer.pad_token_id)
            labels = torch.full((len(batch), width), -100)
            mask = torch.zeros((len(batch), width), dtype=torch.long)
            for row, i in enumerate(batch):
                x, y = encoded[i]
                ids[row, :len(x)], labels[row, :len(y)], mask[row, :len(x)] = torch.tensor(x), torch.tensor(y), 1
            ids, labels, mask = ids.to(device), labels.to(device), mask.to(device)
            with torch.autocast(device, dtype=dtype, enabled=device == 'cuda'):
                hidden = inner.model(input_ids=ids, attention_mask=mask).last_hidden_state
                # project to the vocabulary only where a target token is predicted.
                targets = labels[:, 1:]
                selected = targets != -100
                logits = inner.lm_head(hidden[:, :-1][selected]).float()
            loss = torch.nn.functional.cross_entropy(logits, targets[selected])
            scaler.scale(loss / accumulation).backward()
            running, count = running + loss.item(), count + 1
            if boundary:
                scaler.unscale_(optimizer)
                torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
                scaler.step(optimizer); scaler.update(); scheduler.step(); optimizer.zero_grad(set_to_none=True)
                step += 1; done += 1
                if step % 5 == 0 or step == total_steps:
                    elapsed = time.perf_counter() - started
                    entry = {'step': step, 'epoch': epoch + (index + 1) / len(batches),
                             'loss': running / count, 'lr': scheduler.get_last_lr()[0], 'seconds': elapsed,
                             'eta_minutes': elapsed / (step - resume_step) * (total_steps - step) / 60}
                    log.append(entry)
                    print(json.dumps(entry), flush=True)
                    running, count = 0.0, 0
                if step % args.checkpoint_every == 0:
                    model.save_pretrained(checkpoint)
                    torch.save({'optimizer': optimizer.state_dict(), 'scheduler': scheduler.state_dict(),
                                'scaler': scaler.state_dict(), 'step': step, 'log': log}, checkpoint / 'state.pt')
                if done >= total_steps:
                    break
        epoch += 1
        if args.save_every_epoch and done < total_steps and step > resume_step:
            model.save_pretrained(f'{args.output}/epoch-{epoch}')
        if args.stop_after_epoch == epoch and done < total_steps:
            if step > resume_step:
                model.save_pretrained(checkpoint)
                torch.save({'optimizer': optimizer.state_dict(), 'scheduler': scheduler.state_dict(),
                            'scaler': scaler.state_dict(), 'step': step, 'log': log}, checkpoint / 'state.pt')
            print(f'stopped after epoch {epoch} at step {step}; re-run without --stop-after-epoch to continue')
            return

    model.save_pretrained(args.output)
    write_json(Path(args.output) / 'training.json', {
        **{k: v for k, v in vars(args).items()}, 'examples': len(encoded), 'mean_tokens': mean_tokens,
        'accumulation': accumulation, 'optimizer_steps': total_steps, 'dtype': str(dtype),
        'prompts_sha256': digest(args.prompts), 'gold_sha256': digest(args.gold),
        'script_sha256': digest(__file__), 'log': log,
        'versions': {p: version(p) for p in ['torch', 'transformers', 'peft']},
        'train_seconds': time.perf_counter() - started})


if __name__ == '__main__':
    main()
