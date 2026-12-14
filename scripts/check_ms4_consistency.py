"""Robustness checks for the MS4 consistency signal (CPU, standard library only).

Selects the 30% most confident suggestions overall, and 30% within each target length
so the selected set cannot simply contain more short targets. CIs resample papers.

    python scripts/check_ms4_consistency.py
"""
from collections import Counter, defaultdict
import json
from pathlib import Path
import random
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from common import mean, read_jsonl, write_json


def load(path):
    return {row['example_id']: row for row in read_jsonl(ROOT / path)}


def interval(draws):
    draws = sorted(draws)
    return [draws[int(0.025 * len(draws))], draws[int(0.975 * len(draws)) - 1]]


report = {}
for split in ('dev', 'test'):
    scores = load(f'results/ms4/{split}-ft-prefix-epoch-1-bm25-scores.jsonl')
    predictions = load(f'results/ms4/{split}-ft-prefix-epoch-1-bm25-predictions.jsonl')
    agreement = load(f'results/ms4-lowconf/{split}-mbr-predictions.jsonl')
    signals = {'consistency': lambda e: agreement[e]['consistency'],
               'mean_prob': lambda e: predictions[e]['confidence']}
    quality = lambda ids: mean([scores[e]['rougeL_f1'] for e in ids])

    def top(ids, signal):
        return sorted(ids, key=lambda e: -signals[signal](e))[:int(0.3 * len(ids))]

    def top_by_length(ids, signal):
        return [e for n in (10, 30, 60)
                for e in top([i for i in ids if scores[i]['target_words'] == n], signal)]

    ids, papers = sorted(scores), defaultdict(list)
    for e in ids:
        papers[scores[e]['paper_id']].append(e)
    report[split] = {'all_rougeL': quality(ids)}
    for name, select in (('top30', top), ('top30_within_length', top_by_length)):
        rng, gain, versus = random.Random(5300), [], []
        for _ in range(2000):
            sample = [e for _ in papers for e in papers[rng.choice(sorted(papers))]]
            value = quality(select(sample, 'consistency'))
            gain.append(value - quality(sample))
            versus.append(value - quality(select(sample, 'mean_prob')))
        chosen = select(ids, 'consistency')
        report[split][name] = {
            'consistency': quality(chosen), 'mean_prob': quality(select(ids, 'mean_prob')),
            'consistency_minus_all_ci95': interval(gain),
            'consistency_minus_mean_prob_ci95': interval(versus),
            'selected_target_words': dict(Counter(scores[e]['target_words'] for e in chosen))}
write_json(ROOT / 'results/ms4-lowconf/consistency-checks.json', report)
print(json.dumps(report, indent=1))
