"""Three judges from two companies, a known-answer audit, and corrected numbers (CPU, stdlib).

Judges: Claude Opus 5.5 (main), Claude Sonnet 5.5, and GPT-5.5 (OpenAI, scripts/label_with_gpt.py). Same rubric,
same 554 texts, blind.

Fixed before any GPT label was seen:
  1. Agreement: pairwise agreement and Cohen's kappa. If GPT agrees with Opus about as well as Sonnet does, the
     "two Claude judges share mistakes" worry is smaller.
  2. Known-answer audit (GPT only; we have no Claude access): sensitivity = share of faithful paraphrases of the
     author's text it accepts; specificity = share of swapped-detail and other-paper texts it rejects.
  3. Corrected acceptance rate (Rogan and Gladen, 1978): true rate = (observed + specificity - 1) /
     (sensitivity + specificity - 1), with specificity from the swapped-detail items, the error we care about.
     The audit items are easier than real suggestions, so this correction is a lower bound on the judge's error.
  4. Dawid and Skene (1979): with three judges, estimate each judge's sensitivity and specificity and the true
     acceptance rate without any gold label (EM, conditional independence). The two Claude judges are probably
     not independent, so this is a sensitivity check, not a fact.
  5. The headline results rerun with GPT labels, majority labels and the Dawid-Skene posterior, notably the trained
     probe, which was trained on Opus labels only. Evaluating it on GPT labels removes that circularity.

    python scripts/analyze_ms4_judges3.py
"""
import csv
import json
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT / 'scripts'), str(ROOT)]
from common import mean, write_json
from explore_ms4_low_confidence import interval

OUT = ROOT / 'results/ms4-judges'
JUDGES = ('opus', 'sonnet', 'gpt')


def read(split, tag):
    with (ROOT / f'results/ms4-cuts/{split}-labels{tag}.csv').open(encoding='utf-8-sig') as f:
        return {(r['example_id'], int(r['words'])): r for r in csv.DictReader(f)}


def kappa(a, b):
    po = mean([x == y for x, y in zip(a, b)])
    pa, pb = mean(a), mean(b)
    pe = pa * pb + (1 - pa) * (1 - pb)
    return (po - pe) / (1 - pe) if pe < 1 else float('nan')


def dawid_skene(rows, iterations=500):
    """Binary Dawid-Skene by EM, started from the majority vote."""
    post = [float(sum(r[j] for j in JUDGES) >= 2) for r in rows]
    for _ in range(iterations):
        pi = min(max(mean(post), 1e-4), 1 - 1e-4)
        sens = {j: (sum(p * r[j] for p, r in zip(post, rows)) + 1) / (sum(post) + 2) for j in JUDGES}
        spec = {j: (sum((1 - p) * (1 - r[j]) for p, r in zip(post, rows)) + 1) / (sum(1 - p for p in post) + 2) for j in JUDGES}
        new = []
        for r in rows:
            a, b = pi, 1 - pi
            for j in JUDGES:
                a *= sens[j] if r[j] else 1 - sens[j]
                b *= (1 - spec[j]) if r[j] else spec[j]
            new.append(a / (a + b))
        if max(abs(x - y) for x, y in zip(new, post)) < 1e-9:
            post = new
            break
        post = new
    return post, {'prevalence': mean(post), 'sensitivity': sens, 'specificity': spec}


def rogan_gladen(observed, sens, spec):
    return min(max((observed + spec - 1) / (sens + spec - 1), 0.0), 1.0)


def auroc_within(rows, key, judge):
    wins = pairs = 0.0
    for k in {r['k'] for r in rows}:
        pos = [r[key] for r in rows if r['k'] == k and r[judge]]
        neg = [r[key] for r in rows if r['k'] == k and not r[judge]]
        wins += sum((p > n) + 0.5 * (p == n) for p in pos for n in neg); pairs += len(pos) * len(neg)
    return wins / pairs if pairs else float('nan')


def main():
    OUT.mkdir(exist_ok=True)
    report, data = {}, {}
    for split in ('dev', 'test'):
        o, s, g = read(split, ''), read(split, '-sonnet'), read(split, '-gpt')
        assert o.keys() == s.keys() == g.keys()
        rows = [{'id': e, 'paper': e.rsplit(':', 1)[0], 'k': k, 'opus': float(o[e, k]['acceptable']), 'sonnet': float(s[e, k]['acceptable']),
                 'gpt': float(g[e, k]['acceptable']), 'gpt_error': g[e, k]['error_type'], 'opus_error': o[e, k]['error_type']} for e, k in sorted(o)]
        for r in rows:
            r['majority'] = float(r['opus'] + r['sonnet'] + r['gpt'] >= 2)
            r['strict'] = r['opus'] * r['sonnet']
        data[split] = rows
        report[f'{split}_agreement'] = {f'{a}-{b}': {'agree': mean([r[a] == r[b] for r in rows]), 'kappa': kappa([r[a] for r in rows], [r[b] for r in rows])}
                                        for a, b in (('opus', 'sonnet'), ('opus', 'gpt'), ('sonnet', 'gpt'))}
        report[f'{split}_acceptable_rate'] = {j: mean([r[j] for r in rows]) for j in JUDGES + ('majority',)}
        report[f'{split}_all_three_agree'] = mean([r['opus'] == r['sonnet'] == r['gpt'] for r in rows])

    # 2-3. Known-answer audit of GPT and the corrected acceptance rate
    for split in ('dev', 'test'):
        with (OUT / f'{split}-audit-gpt.csv').open(encoding='utf-8-sig') as f:
            items = [r | {'paper': r['example_id'].rsplit(':', 1)[0]} for r in csv.DictReader(f)]
        part = report[f'{split}_audit_gpt'] = {}
        for kind in ('paraphrase', 'swapped', 'other_paper'):
            group = [r for r in items if r['kind'] == kind]
            right = lambda s: mean([float(int(r['acceptable']) == int(r['expected'])) for r in s])
            part[kind] = {'n': len(group), 'correct': right(group), 'ci95': interval(group, right)}
        part['swapped_error_types_when_rejected'] = {e: sum(r['error_type'] == e for r in items if r['kind'] == 'swapped' and r['acceptable'] == '0')
                                                    for e in ('invented', 'wrong_claim', 'other', 'generic', 'off_topic')}
    sens = mean([report[f'{s}_audit_gpt']['paraphrase']['correct'] for s in ('dev', 'test')])
    spec_swap = mean([report[f'{s}_audit_gpt']['swapped']['correct'] for s in ('dev', 'test')])
    for split, rows in data.items():
        full = [r for r in rows if r['k'] == max(x['k'] for x in rows if x['id'] == r['id'])]
        observed = mean([r['gpt'] for r in full])
        report[f'{split}_gpt_corrected_full'] = {'observed': observed, 'sensitivity': sens, 'specificity_swapped': spec_swap,
                                                 'corrected': rogan_gladen(observed, sens, spec_swap)}

    # 4. Dawid-Skene on all 554 texts together
    both = data['dev'] + data['test']
    post, params = dawid_skene(both)
    for r, p in zip(both, post):
        r['ds'] = p
        r['ds_label'] = float(p > 0.5)
    report['dawid_skene'] = params
    report['dawid_skene_full_suggestions_acceptable'] = {s: mean([r['ds'] for r in data[s] if r['k'] == max(x['k'] for x in data[s] if x['id'] == r['id'])]) for s in data}

    # 5. Headline results under each label set (test, full suggestions)
    predict = json.loads((ROOT / 'results/ms4-trained/predictions.json').read_text())
    with (ROOT / 'results/ms4-labels/ai-test-150.csv').open(encoding='utf-8-sig') as f:
        sheet = list(csv.DictReader(f))
    asked = {r['example_id']: int(r['target_words']) for r in sheet}
    rouge = {json.loads(l)['example_id']: json.loads(l)['rougeL_f1'] for l in (ROOT / 'results/ms4/test-ft-prefix-epoch-1-bm25-scores.jsonl').read_text().splitlines()}
    test_full = {r['id']: r for r in data['test'] if r['k'] == asked[r['id']]}
    full = [test_full[r['example_id']] | {'probe': p, 'ptrue7b': q, 'length': -asked[r['example_id']], 'rouge': rouge[r['example_id']]}
            for r, p, q in zip(sheet, predict['probe_14b_3582_recalibrated']['test'], predict['length+p_true_7b']['test'])]
    head = report['test_full_headline'] = {}
    for judge in ('opus', 'sonnet', 'gpt', 'majority', 'ds_label'):
        y = [r[judge] for r in full]
        top = sorted(full, key=lambda r: -r['probe'])[:45]
        shown = [r for r in full if r['probe'] >= 0.5]
        head[judge] = {'acceptable': mean(y),
                       'rouge_at_least_0.2_but_unacceptable': mean([1 - r[judge] for r in full if r['rouge'] >= 0.2]),
                       'probe_auroc_same_length': auroc_within(full, 'probe', judge),
                       'ptrue7b_auroc_same_length': auroc_within(full, 'ptrue7b', judge),
                       'rouge_auroc_same_length': auroc_within(full, 'rouge', judge),
                       'probe_top30_acceptable': mean([r[judge] for r in top]),
                       'shown_by_probe_acceptable': mean([r[judge] for r in shown]), 'shown_n': len(shown)}
    head['gpt_probe_minus_ptrue7b_ci95'] = interval(full, lambda s: auroc_within(s, 'probe', 'gpt') - auroc_within(s, 'ptrue7b', 'gpt'))
    head['gpt_probe_minus_rouge_ci95'] = interval(full, lambda s: auroc_within(s, 'probe', 'gpt') - auroc_within(s, 'rouge', 'gpt'))
    write_json(OUT / 'judges3-analysis.json', report)
    with (OUT / 'labels-combined.csv').open('w', newline='', encoding='utf-8-sig') as f:
        w = csv.writer(f)
        w.writerow(['split', 'example_id', 'words', 'opus', 'sonnet', 'gpt', 'majority', 'dawid_skene_posterior'])
        for split, rows in data.items():
            for r in rows:
                w.writerow([split, r['id'], r['k'], int(r['opus']), int(r['sonnet']), int(r['gpt']), int(r['majority']), round(r['ds'], 4)])
    print(json.dumps(report, indent=1))


if __name__ == '__main__':
    main()
