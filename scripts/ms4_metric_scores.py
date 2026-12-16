"""Score every AI-labeled MS4 text with four reference metrics (GPU or Apple MPS; CPU works but is slow).

Grace asked whether ROUGE-L and BERTScore penalize a continuation that is vague or gets a detail wrong, and whether
other metrics do better. We now have AI acceptability labels, so we can test that directly instead of by hand.

Texts: every row of results/ms4-cuts/{split}-labels.csv, i.e. each full suggestion of the final system (LoRA + BM25 top 1)
and its first 10 (and 30) words when the request was longer. 281 dev and 273 test texts.
Reference: the author's next k words, where k is the number of words shown.

Metrics, all computed against that reference:
  * ROUGE-L F1, stemmed (same scorer as score.py)
  * BERTScore F1, DistilBERT, 5 layers, no IDF, no rescaling (same settings as score.py)
  * BLEURT (Sellam et al., 2020): Elron/bleurt-large-512, the original BLEURT-large converted to PyTorch
  * Key-detail F1 (ours, from MS3): multiset F1 over numbers, acronyms, mixed-case names and capitalized words that
    don't start a sentence. Undefined when the reference has no such details.

    python scripts/ms4_metric_scores.py --device mps
"""
import argparse
import contextlib
import csv
import io
import json
import os
from pathlib import Path
import re
import sys
from collections import Counter

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT / 'scripts'), str(ROOT)]
os.environ.setdefault('USE_TF', '0')
os.environ.setdefault('USE_FLAX', '0')
with contextlib.redirect_stderr(io.StringIO()):
    from rouge_score import rouge_scorer

OUT = ROOT / 'results/ms4-metrics'
BLEURT = 'Elron/bleurt-large-512'
BLEURT_REVISION = '00397b0917e464c5ca1a45db156d0b836cd65e97'
BERT = 'distilbert/distilbert-base-uncased'
STRIP = '.,;:!?()[]{}"\'`“”‘’*'
GENERIC_CAPS = {'table', 'tables', 'figure', 'figures', 'fig', 'section', 'sec', 'eq', 'equation',
                'appendix', 'algorithm', 'et', 'al', 'i'}
first = lambda text, k: ' '.join(text.split()[:k])


def read_jsonl(path):
    with open(path, encoding='utf-8') as f:
        return [json.loads(line) for line in f]


def key_details(text, prefix=''):
    """Counter of normalized detail tokens in `text`, which continues `prefix` (same rule as MS3 ext2-metrics.py)."""
    details = Counter()
    words = text.split()
    for i, raw in enumerate(words):
        before = (words[i - 1] if i else prefix.rstrip() or '.').rstrip('"\')]}*’”')
        sentence_start = before.endswith(('.', '!', '?')) and not before.endswith('al.')
        for part in re.split(r'[-/–]', raw.strip(STRIP)):
            t = re.sub(r"['’]s$", '', part.strip(STRIP)).rstrip('%')
            if not t:
                continue
            is_detail = (any(c.isdigit() for c in t) or sum(c.isupper() for c in t) >= 2
                         or any(c.isupper() for c in t[1:])
                         or (t[0].isupper() and not sentence_start and t.lower() not in GENERIC_CAPS))
            if is_detail:
                details[t.casefold()] += 1
            sentence_start = False
    return details


def detail_scores(prediction, reference, prefix):
    g, p = key_details(reference, prefix), key_details(prediction, prefix)
    n_g, n_p, match = sum(g.values()), sum(p.values()), sum((g & p).values())
    if not n_g:
        return {'ref_details': 0, 'pred_details': n_p, 'detail_precision': None, 'detail_recall': None, 'detail_f1': None}
    precision, recall = (match / n_p if n_p else 0.0), match / n_g
    f1 = 2 * precision * recall / (precision + recall) if precision + recall else 0.0
    return {'ref_details': n_g, 'pred_details': n_p, 'detail_precision': precision if n_p else None,
            'detail_recall': recall, 'detail_f1': f1}


def texts(split):
    gold = {r['example_id']: r for r in read_jsonl(ROOT / f'data/processed/{split}.jsonl')}
    with (ROOT / f'results/ms4-labels/ai-{split}-150.csv').open(encoding='utf-8-sig') as f:
        sheet = {r['example_id']: r for r in csv.DictReader(f)}
    with (ROOT / f'results/ms4-cuts/{split}-labels.csv').open(encoding='utf-8-sig') as f:
        keys = [(r['example_id'], int(r['words'])) for r in csv.DictReader(f)]
    rows = []
    for e, k in keys:
        g, s = gold[e], sheet[e]
        rows.append({'split': split, 'example_id': e, 'paper_id': g['paper_id'], 'domain': g['domain'],
                     'asked': int(g['target_words']), 'words': k,
                     'shown': first(s['model_continuation'], k), 'reference': first(g['target'], k), 'prefix': g['prefix']})
    return rows


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--device', default='cpu')
    parser.add_argument('--batch-size', type=int, default=16)
    args = parser.parse_args()
    import torch
    from bert_score import BERTScorer
    from transformers import AutoModelForSequenceClassification, AutoTokenizer

    scorer = rouge_scorer.RougeScorer(['rougeL'], use_stemmer=True)
    bert = BERTScorer(model_type=BERT, num_layers=5, lang='en', idf=False, rescale_with_baseline=False,
                      device=args.device, batch_size=args.batch_size)
    tok = AutoTokenizer.from_pretrained(BLEURT, revision=BLEURT_REVISION)
    model = AutoModelForSequenceClassification.from_pretrained(BLEURT, revision=BLEURT_REVISION).to(args.device).eval()

    def bleurt(refs, cands):
        out = []
        for i in range(0, len(refs), args.batch_size):
            enc = tok(refs[i:i + args.batch_size], cands[i:i + args.batch_size], padding=True, truncation=True,
                      max_length=512, return_tensors='pt').to(args.device)
            with torch.inference_mode():
                out += model(**enc).logits[:, 0].float().cpu().tolist()
        return out

    OUT.mkdir(parents=True, exist_ok=True)
    for split in ('dev', 'test'):
        rows = texts(split)
        _, _, f = bert.score([r['shown'] for r in rows], [r['reference'] for r in rows], verbose=False)
        b = bleurt([r['reference'] for r in rows], [r['shown'] for r in rows])
        with (OUT / f'{split}-metric-scores.jsonl').open('w', encoding='utf-8') as file:
            for r, bs, bl in zip(rows, f.tolist(), b):
                r = {k: v for k, v in r.items() if k != 'prefix'} | {
                    'rougeL_f1': scorer.score(r['reference'], r['shown'])['rougeL'].fmeasure,
                    'bertscore_f1': bs, 'bleurt': bl, **detail_scores(r['shown'], r['reference'], r['prefix'])}
                file.write(json.dumps(r, ensure_ascii=False) + '\n')
        print(split, len(rows), 'texts scored', flush=True)

    # sanity check that reruns the MS3 BLEURT probe: identical, paraphrase, one wrong number, vague
    ref = 'we train for 30 epochs with a batch size of 256 on ImageNet'
    cands = [ref, 'the model is trained on ImageNet for 30 epochs using batches of 256',
             'we train for 90 epochs with a batch size of 256 on ImageNet', 'we follow the standard training setup']
    (OUT / 'sanity.json').write_text(json.dumps({'bleurt_identical_paraphrase_wrongnumber_vague': bleurt([ref] * 4, cands),
                                                 'checkpoint': f'{BLEURT}@{BLEURT_REVISION}'}, indent=1))


if __name__ == '__main__':
    main()
