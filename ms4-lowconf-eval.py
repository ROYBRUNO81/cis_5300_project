"""MS4 Extension 2b: act on low-confidence suggestions, and better confidence signals.

Primary system: LoRA (ft-prefix/epoch-1) + BM25, the selected MS4 system.

Interventions on low-confidence suggestions (paired paper-bootstrap CIs vs primary):
  A. PRE-REGISTERED cascade: if the primary's mean token probability is below tau, use
     Qwen2.5-7B (NF4) + BM25 instead. tau = 20th percentile of the primary's DEV
     confidence (chosen on dev before the 7B test run; frozen for test).
  B. Cascade triggered by sampling consistency instead (same 20% dev rule).
  C. MBR on low-confidence only: replace low-confidence greedy outputs with the MBR choice.
  D. MBR on everything.
  plus a sweep of the cascade fraction (reported as exploratory).

Confidence signals on the primary (AUROC for ROUGE-L >= 0.20, the Ext2 threshold):
  mean token probability (baseline), mean sample probability, consistency (mean ROUGE-L
  between greedy and samples), and their rank average.

Hidden-state probe (frozen BM25 system, same data as Ext2): logistic regression on
ms4-probe-features.py vectors, trained on train papers, compared to Ext2's signals.

    python ms4-lowconf-eval.py mbr --samples dev-samples.jsonl --primary dev-primary.jsonl --output dev-mbr.jsonl
    python ms4-lowconf-eval.py eval --config lowconf-inputs.json --output summary.json
"""
import argparse
from collections import defaultdict
import json
from pathlib import Path
import random

from rouge_score import rouge_scorer

from common import read_jsonl, write_json, write_jsonl

GOOD = 0.20
SCORER = rouge_scorer.RougeScorer(['rougeL'], use_stemmer=True)


def rouge(a, b):
    if not a.strip() or not b.strip():
        return 0.0
    return SCORER.score(a, b)['rougeL'].fmeasure


def mean(values):
    values = list(values)
    return sum(values) / len(values) if values else float('nan')


def mbr_choice(greedy, samples):
    """Candidate with the highest mean ROUGE-L to all other candidates; greedy wins ties."""
    candidates = [greedy] + [s['text'] for s in samples]
    best, best_utility = 0, -1.0
    for i, c in enumerate(candidates):
        utility = mean(rouge(c, o) for j, o in enumerate(candidates) if j != i)
        if utility > best_utility + 1e-12:
            best, best_utility = i, utility
    return best, best_utility


def consistency(greedy, samples):
    return mean(rouge(greedy, s['text']) for s in samples)


def auroc(score, label):
    pos = [s for s, y in zip(score, label) if y]
    neg = [s for s, y in zip(score, label) if not y]
    if not pos or not neg:
        return float('nan')
    wins = sum((p > n) + 0.5 * (p == n) for p in pos for n in neg)
    return wins / (len(pos) * len(neg))


def spearman(a, b):
    def rank(x):
        order = sorted(range(len(x)), key=lambda i: x[i])
        r = [0.0] * len(x)
        i = 0
        while i < len(order):
            j = i
            while j + 1 < len(order) and x[order[j + 1]] == x[order[i]]:
                j += 1
            for k in range(i, j + 1):
                r[order[k]] = (i + j) / 2
            i = j + 1
        return r
    ra, rb = rank(a), rank(b)
    ma, mb = mean(ra), mean(rb)
    cov = sum((x - ma) * (y - mb) for x, y in zip(ra, rb))
    var = (sum((x - ma) ** 2 for x in ra) * sum((y - mb) ** 2 for y in rb)) ** 0.5
    return cov / var if var else float('nan')


def rank01(values):
    order = sorted(range(len(values)), key=lambda i: values[i])
    r = [0.0] * len(values)
    for position, i in enumerate(order):
        r[i] = position / max(1, len(values) - 1)
    return r


def bootstrap(papers, statistic, iterations=2000, seed=5300):
    groups = defaultdict(list)
    for i, p in enumerate(papers):
        groups[p].append(i)
    keys, rng, draws = sorted(groups), random.Random(seed), []
    for _ in range(iterations):
        idx = [i for p in (rng.choice(keys) for _ in keys) for i in groups[p]]
        value = statistic(idx)
        if value == value:
            draws.append(value)
    draws.sort()
    return [draws[int(0.025 * len(draws))], draws[int(0.975 * len(draws)) - 1]]


def quantile(values, q):
    values = sorted(values)
    return values[min(len(values) - 1, int(q * len(values)))]


def scores_by_id(path):
    return {r['example_id']: r for r in read_jsonl(path)}


def command_mbr(args):
    primary = {r['example_id']: r for r in read_jsonl(args.primary)}
    rows = []
    for r in read_jsonl(args.samples):
        greedy = primary[r['example_id']]['prediction']
        index, utility = mbr_choice(greedy, r['samples'])
        text = greedy if index == 0 else r['samples'][index - 1]['text']
        rows.append({'example_id': r['example_id'], 'prediction': text, 'mbr_index': index,
                     'mbr_utility': utility, 'consistency': consistency(greedy, r['samples']),
                     'sample_confidence': mean(s['confidence'] for s in r['samples'])})
    write_jsonl(args.output, rows)
    print(f'{args.output}: MBR kept greedy for {sum(r["mbr_index"] == 0 for r in rows)}/{len(rows)}')


def intervention(name, ids, papers, base, swap, low):
    """base/swap: per-id dicts with rougeL_f1, bertscore_f1. low: set of ids to swap."""
    def value(i, metric):
        return (swap if ids[i] in low else base)[ids[i]][metric]
    out = {'name': name, 'n': len(ids), 'fraction_swapped': len(low) / len(ids)}
    for metric in ('rougeL_f1', 'bertscore_f1'):
        before = [base[e][metric] for e in ids]
        after = [value(i, metric) for i in range(len(ids))]
        diff = [a - b for a, b in zip(after, before)]
        out[metric] = mean(after)
        out[f'{metric}_primary'] = mean(before)
        out[f'{metric}_diff'] = mean(diff)
        out[f'{metric}_diff_ci95'] = bootstrap(papers, lambda idx: mean(diff[i] for i in idx))
    lows = [e for e in ids if e in low]
    out['low_subset_rougeL_before'] = mean(base[e]['rougeL_f1'] for e in lows)
    out['low_subset_rougeL_after'] = mean(swap[e]['rougeL_f1'] for e in lows)
    return out


def signal_report(ids, papers, quality, signals):
    good = [q >= GOOD for q in quality]
    report = {}
    for name, values in signals.items():
        v = [values[e] for e in ids]
        top = sorted(range(len(ids)), key=lambda i: -v[i])[:int(0.3 * len(ids))]
        report[name] = {'auroc_good': auroc(v, good),
                        'auroc_ci95': bootstrap(papers, lambda idx: auroc([v[i] for i in idx], [good[i] for i in idx]), 1000),
                        'spearman_rougeL': spearman(v, quality),
                        'rougeL_top30': mean(quality[i] for i in top)}
    base = [signals['mean_prob'][e] for e in ids]
    for name, values in signals.items():
        if name != 'mean_prob':
            v = [values[e] for e in ids]
            report[name]['minus_mean_prob_auroc_ci95'] = bootstrap(papers, lambda idx: auroc(
                [v[i] for i in idx], [good[i] for i in idx]) - auroc([base[i] for i in idx], [good[i] for i in idx]), 1000)
    return report


def probe_report(config):
    import numpy as np
    from sklearn.linear_model import LogisticRegression
    from sklearn.model_selection import GroupKFold
    from sklearn.metrics import roc_auc_score
    from sklearn.pipeline import make_pipeline
    from sklearn.preprocessing import StandardScaler
    from sklearn.decomposition import PCA

    def load(split):
        data = np.load(config['probe'][split]['features'])
        scores = scores_by_id(config['probe'][split]['scores'])
        ids = list(data['ids'])
        y = np.array([scores[e]['rougeL_f1'] >= GOOD for e in ids], int)
        papers = [scores[e]['paper_id'] for e in ids]
        return ids, data['x'], y, papers, int(data['hidden']), list(data['layers'])

    ids, x, y, papers, hidden, layers = load('train')
    blocks = {'all': slice(None)}
    for k, layer in enumerate(layers):
        blocks[f'layer{layer}'] = slice(2 * k * hidden, 2 * (k + 1) * hidden)

    def model(c):
        return make_pipeline(StandardScaler(), PCA(n_components=128, random_state=5300),
                             LogisticRegression(C=c, max_iter=2000))

    cv = {}
    for block, cols in blocks.items():
        for c in (0.001, 0.01, 0.1):
            aucs = []
            for tr, te in GroupKFold(5).split(x, y, papers):
                m = model(c).fit(x[tr][:, cols], y[tr])
                aucs.append(roc_auc_score(y[te], m.predict_proba(x[te][:, cols])[:, 1]))
            cv[f'{block}/C={c}'] = float(np.mean(aucs))
    best = max(cv, key=cv.get)
    block, c = best.split('/C=')
    final = model(float(c)).fit(x[:, blocks[block]], y)
    out = {'train_cv_auroc': cv, 'selected': best, 'splits': {}}
    for split in ('dev', 'test'):
        ids_s, xs, ys, papers_s, _, _ = load(split)
        p = final.predict_proba(xs[:, blocks[block]])[:, 1]
        ext2 = {r['example_id']: r for r in json.loads(Path(config['ext2_per_example']).read_text())[split]}
        rows = {'probe': list(p), 'mean_prob': [ext2[e]['saved_mean_prob'] for e in ids_s],
                'ext2_learned': [ext2[e]['learned'] for e in ids_s]}
        good = list(ys)
        out['splits'][split] = {name: {'auroc_good': auroc(v, good),
                                       'auroc_ci95': bootstrap(papers_s, lambda idx: auroc([v[i] for i in idx], [good[i] for i in idx]), 1000)}
                                for name, v in rows.items()}
        out['splits'][split]['probe_minus_mean_prob_ci95'] = bootstrap(papers_s, lambda idx: auroc(
            [rows['probe'][i] for i in idx], [good[i] for i in idx]) - auroc([rows['mean_prob'][i] for i in idx], [good[i] for i in idx]), 1000)
    return out


def command_eval(args):
    config = json.loads(Path(args.config).read_text())
    summary = {'good_threshold_rougeL': GOOD, 'splits': {}}
    data = {}
    for split in ('dev', 'test'):
        c = config[split]
        preds = {r['example_id']: r for r in read_jsonl(c['primary_predictions'])}
        base = scores_by_id(c['primary_scores'])
        ids = sorted(base)
        d = {'ids': ids, 'papers': [base[e]['paper_id'] for e in ids], 'base': base,
             'conf': {e: preds[e]['confidence'] for e in ids}}
        if c.get('fallback_scores') and Path(c['fallback_scores']).exists():
            d['fallback'] = scores_by_id(c['fallback_scores'])
        if c.get('mbr_predictions') and Path(c['mbr_predictions']).exists():
            mbr = {r['example_id']: r for r in read_jsonl(c['mbr_predictions'])}
            d['mbr'] = scores_by_id(c['mbr_scores'])
            d['consistency'] = {e: mbr[e]['consistency'] for e in ids}
            d['sample_conf'] = {e: mbr[e]['sample_confidence'] for e in ids}
            d['mbr_changed'] = sum(mbr[e]['mbr_index'] != 0 for e in ids) / len(ids)
        data[split] = d

    q = config.get('cascade_fraction', 0.2)
    dev = data['dev']
    tau = {'mean_prob': quantile(dev['conf'].values(), q)}
    if 'consistency' in dev:
        tau['consistency'] = quantile(dev['consistency'].values(), q)
    summary['preregistered'] = {'cascade_fraction_on_dev': q, 'thresholds_from_dev': tau,
                                'primary_rule': 'A: cascade to 7B when mean token probability < tau'}

    for split, d in data.items():
        ids, papers, base = d['ids'], d['papers'], d['base']
        result = {'n': len(ids), 'interventions': [], 'cascade_sweep_exploratory': []}
        low_prob = {e for e in ids if d['conf'][e] < tau['mean_prob']}
        if 'fallback' in d:
            result['interventions'].append(intervention('A_cascade7b_low_mean_prob (pre-registered)', ids, papers, base, d['fallback'], low_prob))
            result['interventions'].append(intervention('7b_everywhere (reference)', ids, papers, base, d['fallback'], set(ids)))
            order = sorted(ids, key=lambda e: d['conf'][e])
            for frac in (0.1, 0.2, 0.3, 0.4, 0.5):
                low = set(order[:int(frac * len(ids))])
                r = intervention(f'cascade7b_lowest_{int(frac * 100)}pct_by_rank', ids, papers, base, d['fallback'], low)
                result['cascade_sweep_exploratory'].append(r)
        if 'mbr' in d:
            low_cons = {e for e in ids if d['consistency'][e] < tau['consistency']}
            if 'fallback' in d:
                result['interventions'].append(intervention('B_cascade7b_low_consistency', ids, papers, base, d['fallback'], low_cons))
            result['interventions'].append(intervention('C_mbr_on_low_mean_prob', ids, papers, base, d['mbr'], low_prob))
            result['interventions'].append(intervention('C2_mbr_on_low_consistency', ids, papers, base, d['mbr'], low_cons))
            result['interventions'].append(intervention('D_mbr_everywhere', ids, papers, base, d['mbr'], set(ids)))
            result['mbr_changed_fraction'] = d['mbr_changed']
            quality = [base[e]['rougeL_f1'] for e in ids]
            cons_rank, prob_rank = rank01([d['consistency'][e] for e in ids]), rank01([d['conf'][e] for e in ids])
            signals = {'mean_prob': d['conf'], 'sample_mean_prob': d['sample_conf'], 'consistency': d['consistency'],
                       'consistency_plus_mean_prob_rank': {e: cons_rank[i] + prob_rank[i] for i, e in enumerate(ids)}}
            result['signals'] = signal_report(ids, papers, quality, signals)
        summary['splits'][split] = result

    if config.get('probe') and all(Path(config['probe'][s]['features']).exists() for s in ('train', 'dev', 'test')):
        summary['probe'] = probe_report(config)
    write_json(args.output, json.loads(json.dumps(summary).replace('NaN', 'null')))
    show(summary)


def show(summary):
    print('thresholds from dev:', summary['preregistered']['thresholds_from_dev'])
    for split, r in summary['splits'].items():
        print(f'\n== {split} (n={r["n"]}) ==')
        for x in r['interventions'] + r['cascade_sweep_exploratory']:
            print(f"  {x['name']:<48} swap {x['fraction_swapped']:.2f}  R-L {x['rougeL_f1']:.4f} "
                  f"({x['rougeL_f1_diff']:+.4f} [{x['rougeL_f1_diff_ci95'][0]:+.4f}, {x['rougeL_f1_diff_ci95'][1]:+.4f}])  "
                  f"BS {x['bertscore_f1_diff']:+.4f}  low subset {x['low_subset_rougeL_before']:.3f}->{x['low_subset_rougeL_after']:.3f}")
        for name, s in r.get('signals', {}).items():
            print(f"  signal {name:<34} AUROC {s['auroc_good']:.3f} [{s['auroc_ci95'][0]:.3f}, {s['auroc_ci95'][1]:.3f}] "
                  f"rho {s['spearman_rougeL']:+.3f} top30 {s['rougeL_top30']:.3f}")
    if 'probe' in summary:
        p = summary['probe']
        print('\nprobe selected', p['selected'], 'train CV AUROC', round(p['train_cv_auroc'][p['selected']], 3))
        for split, r in p['splits'].items():
            print(' ', split, {k: round(v['auroc_good'], 3) for k, v in r.items() if isinstance(v, dict)},
                  'probe-mean_prob CI', [round(v, 3) for v in r['probe_minus_mean_prob_ci95']])


def main():
    parser = argparse.ArgumentParser()
    sub = parser.add_subparsers(dest='command', required=True)
    m = sub.add_parser('mbr')
    m.add_argument('--samples', required=True)
    m.add_argument('--primary', required=True)
    m.add_argument('--output', required=True)
    e = sub.add_parser('eval')
    e.add_argument('--config', required=True)
    e.add_argument('--output', required=True)
    args = parser.parse_args()
    command_mbr(args) if args.command == 'mbr' else command_eval(args)


if __name__ == '__main__':
    main()
