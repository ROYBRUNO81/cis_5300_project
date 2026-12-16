"""AlignScore (Zha et al., 2023): a fact-checking metric, used two ways on every AI-labeled MS4 text (GPU or MPS).

AlignScore is RoBERTa-large trained on many fact-alignment tasks (NLI, QA, paraphrase, fact checking, summarization
consistency). It asks: is the claim supported by the context? We use the official checkpoint and its default
"nli_sp" scoring: the context is split into chunks of about 350 words, the claim into sentences; each claim sentence
takes its best-supported chunk (probability of the "aligned" class), and the score is the mean over claim sentences.

  alignscore_ref   context = the author's next k words, claim = the k words shown.
                   A *reference metric* built to catch wrong facts (Grace's question).
  alignscore_src   context = the prefix + retrieved passage, claim = the k words shown.
                   A *reference-free confidence signal*, a stronger version of the NLI check that failed.

We load the Lightning checkpoint into plain transformers modules (base model + 3-way head) instead of installing the
alignscore package; the forward pass is the same as alignscore/src/alignscore/model.py.

    python scripts/ms4_alignscore.py --device mps
"""
import argparse
import csv
import json
from pathlib import Path
import re

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / 'results/ms4-metrics'
CKPT = ('yzha/AlignScore', 'AlignScore-large.ckpt')
BASE = 'FacebookAI/roberta-large'


def sentences(text):
    parts = [p for p in re.split(r'(?<=[.!?])\s+(?=[A-Z(\[])', text.strip()) if p]
    return parts or ['']


class AlignScore:
    def __init__(self, device, batch_size=16):
        import torch
        from huggingface_hub import hf_hub_download
        from transformers import AutoConfig, AutoTokenizer, RobertaModel
        self.torch, self.device, self.batch_size = torch, device, batch_size
        state = torch.load(hf_hub_download(*CKPT), map_location='cpu', weights_only=False)['state_dict']
        self.base = RobertaModel(AutoConfig.from_pretrained(BASE))
        missing, _ = self.base.load_state_dict({k[len('base_model.'):]: v for k, v in state.items() if k.startswith('base_model.')}, strict=False)
        assert not [m for m in missing if 'position_ids' not in m], missing
        self.tri = torch.nn.Linear(self.base.config.hidden_size, 3)
        self.tri.load_state_dict({'weight': state['tri_layer.weight'], 'bias': state['tri_layer.bias']})
        self.base.to(device).eval(); self.tri.to(device).eval()
        self.tok = AutoTokenizer.from_pretrained(BASE)

    def pairs(self, premises, hypos):
        out = []
        for i in range(0, len(premises), self.batch_size):
            enc = self.tok(premises[i:i + self.batch_size], hypos[i:i + self.batch_size], truncation='only_first',
                           padding=True, max_length=512, return_tensors='pt').to(self.device)
            with self.torch.inference_mode():
                pooled = self.base(**enc).pooler_output
                out += self.torch.softmax(self.tri(pooled), -1)[:, 0].float().cpu().tolist()
        return out

    def __call__(self, contexts, claims):
        """Official nli_sp aggregation: max over context chunks, mean over claim sentences."""
        jobs, shape = [], []
        for context, claim in zip(contexts, claims):
            sents = sentences(context)
            size = max(len(sents) // (len(context.split()) // 350 + 1), 1)
            chunks = [' '.join(sents[i:i + size]) for i in range(0, len(sents), size)]
            hyps = sentences(claim)
            shape.append((len(chunks), len(hyps)))
            jobs += [(c, h) for c in chunks for h in hyps]
        flat = self.pairs([c for c, _ in jobs], [h for _, h in jobs])
        scores, at = [], 0
        for n_c, n_h in shape:
            block = flat[at:at + n_c * n_h]; at += n_c * n_h
            scores.append(sum(max(block[c * n_h + h] for c in range(n_c)) for h in range(n_h)) / n_h)
        return scores


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--device', default='cpu')
    args = parser.parse_args()
    model = AlignScore(args.device)
    ref = 'we train for 30 epochs with a batch size of 256 on ImageNet'
    cands = [ref, 'the model is trained on ImageNet for 30 epochs using batches of 256',
             'we train for 90 epochs with a batch size of 256 on ImageNet', 'we follow the standard training setup']
    sanity = {'alignscore_identical_paraphrase_wrongnumber_vague': model([ref] * 4, cands), 'checkpoint': '/'.join(CKPT)}
    print(sanity, flush=True)
    for split in ('dev', 'test'):
        with (ROOT / f'results/ms4-labels/ai-{split}-150.csv').open(encoding='utf-8-sig') as f:
            source = {r['example_id']: r['prefix'] + ' ' + r['retrieved_passage'] for r in csv.DictReader(f)}
        rows = [json.loads(l) for l in (OUT / f'{split}-metric-scores.jsonl').read_text(encoding='utf-8').splitlines()]
        refs = model([r['reference'] for r in rows], [r['shown'] for r in rows])
        srcs = model([source[r['example_id']] for r in rows], [r['shown'] for r in rows])
        with (OUT / f'{split}-alignscore.jsonl').open('w', encoding='utf-8') as file:
            for r, a, b in zip(rows, refs, srcs):
                file.write(json.dumps({'example_id': r['example_id'], 'words': r['words'], 'alignscore_ref': a, 'alignscore_src': b}) + '\n')
        print(split, len(rows), 'texts scored', flush=True)
    (OUT / 'alignscore-sanity.json').write_text(json.dumps(sanity, indent=1))


if __name__ == '__main__':
    main()
