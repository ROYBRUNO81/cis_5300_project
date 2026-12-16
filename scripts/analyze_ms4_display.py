"""How can the system show its own confidence to the writer, and can the writer trust what it shows? (CPU)

Grace asked how the model can present its calibration to the user. A writer should see three things, and each is
checked here on labels the display never saw:

  1. A calibrated number. Reliability of the trained 14B probe (Extension 5) on dev (out of fold) and test, against
     length + P(True) 7B and length alone. Full suggestions only: per-text probe scores for the 10- and 30-word cuts
     need hidden states that are not in the repo.
  2. A plain band with a track record. Bands fixed before looking: below 0.5 the suggestion is hidden (the same
     cutoff as the Objective C value rule at equal cost), 0.5 to 0.75 is "check it", 0.75 and up is "likely fine".
     The writer sees the band and its dev track record ("of past suggestions in this band, X% were kept");
     test checks whether that track record holds.
  3. Highlighted risky words: numbers, acronyms and names in the suggestion that appear nowhere in the prefix or the
     retrieved passage (the MS3 key-detail rule, reference free). Checked on all 554 labeled texts, full and cut:
     are flagged texts less often acceptable, and is the highlighted word the one the judge's note blames?

Labels: Claude Opus 5.5 (main) and Claude Sonnet 5.5, blind. No person has labeled these texts.

    python scripts/analyze_ms4_display.py
"""
import csv
import json
from pathlib import Path
import random
import re
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT / 'scripts'), str(ROOT)]
from common import mean, write_json
from explore_ms4_low_confidence import STOP, brier, ece, interval
from ms4_metric_scores import key_details

OUT = ROOT / 'results/ms4-display'
SCORES = {'probe_14b_3582_recalibrated': 'Trained 14B probe', 'length+p_true_7b': 'Length + P(True) 7B', 'length': 'Length only'}
CHAR = 0.602 * 19  # Menlo advance width at 19 px
BANDS = [(0.75, 'likely fine'), (0.5, 'check it'), (0.0, 'hidden')]
first = lambda text, k: ' '.join(text.split()[:k])


def band(p):
    return next(name for cut, name in BANDS if p >= cut)


def sheet(split):
    with (ROOT / f'results/ms4-labels/ai-{split}-150.csv').open(encoding='utf-8-sig') as f:
        return list(csv.DictReader(f))


def cut_labels(split, tag=''):
    with (ROOT / f'results/ms4-cuts/{split}-labels{tag}.csv').open(encoding='utf-8-sig') as f:
        return {(r['example_id'], int(r['words'])): r for r in csv.DictReader(f)}


def risky(text, source, prefix):
    """Detail tokens of `text` that never occur in the source (prefix + passage)."""
    low = source.casefold()
    return sorted({t for t in key_details(text, prefix) if t not in low})


def reliability(p, y, bins=5):
    order = sorted(range(len(p)), key=lambda i: p[i])
    return [[mean([p[i] for i in idx]), mean([y[i] for i in idx]), len(idx)]
            for k in range(bins) for idx in [order[k * len(p) // bins:(k + 1) * len(p) // bins]]]


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    predict = json.loads((ROOT / 'results/ms4-trained/predictions.json').read_text())
    report = {}
    full = {}
    for split in ('dev', 'test'):
        rows = sheet(split)
        sonnet = cut_labels(split, '-sonnet')
        full[split] = [{'id': r['example_id'], 'paper': r['example_id'].rsplit(':', 1)[0], 'asked': int(r['target_words']),
                        'good': float(r['acceptable']), 'sonnet': float(sonnet[r['example_id'], int(r['target_words'])]['acceptable']),
                        'text': r['model_continuation'], 'author': r['author_continuation'], 'prefix': r['prefix'],
                        'source': r['prefix'] + ' ' + r['retrieved_passage'], 'error': r['error_type'], 'note': r['notes'],
                        **{name: predict[name][split][i] for name in SCORES}} for i, r in enumerate(rows)]

    # 1. Calibration of the number the writer would see
    for split, rows in full.items():
        part = report[f'{split}_calibration'] = {}
        for name in SCORES:
            for judge in ('good', 'sonnet'):
                p, y = [r[name] for r in rows], [r[judge] for r in rows]
                part[f'{name}|{"opus" if judge == "good" else "sonnet"}'] = {
                    'brier': brier(p, y), 'ece5': ece(p, y), 'mean_predicted': mean(p), 'mean_acceptable': mean(y),
                    'reliability_5bins': reliability(p, y)}
    test = full['test']
    report['test_ece_probe_minus_p_true_7b_ci95'] = interval(test, lambda s: ece([r['probe_14b_3582_recalibrated'] for r in s], [r['good'] for r in s])
                                                             - ece([r['length+p_true_7b'] for r in s], [r['good'] for r in s]))

    # 2. Bands with a track record learned on dev
    score = 'probe_14b_3582_recalibrated'
    record = {name: mean([r['good'] for r in full['dev'] if band(r[score]) == name]) for _, name in BANDS}
    report['bands'] = {}
    for _, name in BANDS:
        d = [r for r in full['dev'] if band(r[score]) == name]
        t = [r for r in test if band(r[score]) == name]
        report['bands'][name] = {
            'dev_n': len(d), 'dev_track_record': record[name], 'dev_mean_score': mean([r[score] for r in d]),
            'test_n': len(t), 'test_acceptable_opus': mean([r['good'] for r in t]), 'test_acceptable_sonnet': mean([r['sonnet'] for r in t]),
            'test_mean_score': mean([r[score] for r in t]),
            'test_acceptable_ci95': interval(t, lambda s: mean([r['good'] for r in s])) if t else None,
            'test_by_length': {k: [len([r for r in t if r['asked'] == k]), mean([r['good'] for r in t if r['asked'] == k])] for k in (10, 30, 60)}}

    # 3. Risky words on every labeled text (full + cuts)
    texts = []
    for split in ('dev', 'test'):
        base = {r['id']: r for r in full[split]}
        sonnet = cut_labels(split, '-sonnet')
        for (e, k), lab in cut_labels(split).items():
            r = base[e]
            shown = first(r['text'], k)
            texts.append({'split': split, 'id': e, 'paper': r['paper'], 'k': k, 'full': k == r['asked'], 'shown': shown,
                          'good': float(lab['acceptable']), 'sonnet': float(sonnet[e, k]['acceptable']),
                          'error': lab['error_type'], 'note': lab['notes'], 'risky': risky(shown, r['source'], r['prefix'])})
    flagged = [t for t in texts if t['risky']]
    clean = [t for t in texts if not t['risky']]
    rk = report['risky_words'] = {
        'n_texts': len(texts), 'flagged_share': len(flagged) / len(texts),
        'acceptable_flagged': {j: mean([t[j] for t in flagged]) for j in ('good', 'sonnet')},
        'acceptable_not_flagged': {j: mean([t[j] for t in clean]) for j in ('good', 'sonnet')},
        'difference_ci95_opus': interval(texts, lambda s: mean([t['good'] for t in s if t['risky']]) - mean([t['good'] for t in s if not t['risky']])),
        'by_length': {k: {'flagged': [len(f), mean([t['good'] for t in f])], 'not_flagged': [len(c), mean([t['good'] for t in c])]}
                      for k in (10, 30, 60) for f, c in [([t for t in flagged if t['k'] == k], [t for t in clean if t['k'] == k])]},
        'error_types_when_flagged_and_unacceptable': {}}
    for t in flagged:
        if not t['good']:
            rk['error_types_when_flagged_and_unacceptable'][t['error']] = rk['error_types_when_flagged_and_unacceptable'].get(t['error'], 0) + 1
    # Is the highlight on the error? Share of highlighted tokens the judge's note names, against random content words of the same texts.
    bad = [t for t in flagged if not t['good'] and t['note']]
    content = lambda t: [w for w in {re.sub(r'\W+$|^\W+', '', w).casefold() for w in t['shown'].split()} if len(w) > 2 and w not in STOP]
    hit = [mean([tok in t['note'].casefold() for tok in t['risky']]) for t in bad]
    base_rate = [mean([w in t['note'].casefold() for w in content(t)]) for t in bad if content(t)]
    rk['highlight_named_in_judge_note'] = {'n_texts': len(bad), 'highlighted_word_named': mean(hit), 'random_content_word_named': mean(base_rate),
                                           'texts_where_any_highlight_named': mean([any(tok in t['note'].casefold() for tok in t['risky']) for t in bad])}
    # Does the highlight still matter after the score has decided to show? (full suggestions, test, shown = probe >= 0.5)
    shown = [r for r in test if r[score] >= 0.5]
    for r in shown:
        r['risky'] = risky(r['text'], r['source'], r['prefix'])
    rk['test_shown_full_suggestions'] = {'n': len(shown), 'flagged': [sum(bool(r['risky']) for r in shown), mean([r['good'] for r in shown if r['risky']])],
                                         'not_flagged': [sum(not r['risky'] for r in shown), mean([r['good'] for r in shown if not r['risky']])]}
    for t in texts:
        t.pop('note')
    (OUT / 'risky-words.jsonl').write_text(''.join(json.dumps(t, ensure_ascii=False) + '\n' for t in texts), encoding='utf-8')

    # Examples for the mockup, chosen by rule: the most confident acceptable test suggestion, the least confident
    # "check it" suggestion that has a highlighted word, and the grant-number suggestion from the plan.
    for r in test:
        r['risky'] = risky(r['text'], r['source'], r['prefix'])
    high = max([r for r in test if r['good']], key=lambda r: r[score])
    check = min([r for r in test if band(r[score]) == 'check it' and r['risky']], key=lambda r: r[score])
    grant = next(r for r in test if '62073202' in r['text'])
    metrics = {m['example_id']: m for m in map(json.loads, (ROOT / 'results/ms4-metrics/test-metric-scores.jsonl').read_text(encoding='utf-8').splitlines())
               if m['words'] == m['asked']}
    report['mockup_examples'] = [{k: r[k] for k in ('id', 'asked', 'text', 'author', 'good', 'error', 'note', score, 'risky')}
                                 | {'band': band(r[score]), 'track_record': record[band(r[score])], 'prefix_tail': ' '.join(r['prefix'].split()[-16:]),
                                    'rougeL_f1': metrics[r['id']]['rougeL_f1']} for r in (high, check, grant)]
    write_json(OUT / 'display-analysis.json', report)
    plot(report)
    mockup(report)
    print(json.dumps({k: v for k, v in report.items() if k not in ('dev_calibration',)}, indent=1))


def plot(report):
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    plt.rcParams.update({'font.family': 'Arial', 'font.size': 12})
    colors = {'probe_14b_3582_recalibrated': '#15803D', 'length+p_true_7b': '#B45309', 'length': '#94A3B8'}
    fig, axes = plt.subplots(1, 2, figsize=(11, 5.2), dpi=200, sharey=True)
    for ax, split in zip(axes, ('dev', 'test')):
        ax.plot([0, 1], [0, 1], ls='--', color='#CBD5E1', lw=1.2, label='Perfect calibration')
        for name, label in SCORES.items():
            part = report[f'{split}_calibration'][f'{name}|opus']
            xs, ys = [b[0] for b in part['reliability_5bins']], [b[1] for b in part['reliability_5bins']]
            ax.plot(xs, ys, marker='o', color=colors[name], lw=2, label=f"{label} (ECE {part['ece5']:.3f})")
        ax.set_title(f"{split.capitalize()}: 150 full suggestions, 5 bins of 30", color='#475569', loc='left', fontsize=12)
        ax.set_xlabel('Predicted chance the writer keeps it'); ax.set_xlim(0, 1); ax.set_ylim(0, 1)
        for s in ('top', 'right'):
            ax.spines[s].set_visible(False)
        ax.grid(color='#E2E8F0'); ax.set_axisbelow(True)
        ax.legend(frameon=False, fontsize=9.5, loc='upper left')
    axes[0].set_ylabel('Share actually acceptable (Opus judge)')
    fig.tight_layout()
    fig.savefig(OUT / 'reliability.png')



def wrap(text, width):
    lines, line = [], ''
    for w in text.split():
        if len(line) + len(w) + 1 > width and line:
            lines.append(line); line = w
        else:
            line = (line + ' ' + w).strip()
    return lines + [line]


def esc(t):
    return t.replace('&', '&amp;').replace('<', '&lt;').replace('>', '&gt;')


def mockup(report):
    """A drawing of what the writer sees for three real test suggestions; rendered to PNG with rsvg-convert if present."""
    import shutil
    import subprocess
    style = {'likely fine': ('#15803D', '#DCFCE7', 'Likely fine'), 'check it': ('#B45309', '#FEF3C7', 'Check it'), 'hidden': ('#64748B', '#F1F5F9', 'Hidden')}
    W, card_h, top = 1500, 250, 120
    svg = [f'<svg xmlns="http://www.w3.org/2000/svg" width="{W}" height="{top + 3 * (card_h + 24) + 40}" font-family="Helvetica, Arial, sans-serif">',
           f'<rect width="100%" height="100%" fill="#F8FAFC"/>',
           '<text x="40" y="52" font-size="30" font-weight="700" fill="#0F172A">What the writer sees: confidence, its track record, and risky words</text>',
           '<text x="40" y="86" font-size="17" fill="#475569">Three real test suggestions. Score: trained 14B probe, calibrated on dev. Track record: share of dev suggestions in the same band that the judge accepted.</text>']
    for i, ex in enumerate(report['mockup_examples']):
        y = top + i * (card_h + 24)
        color, fill, label = style[ex['band']]
        svg.append(f'<rect x="40" y="{y}" width="{W - 80}" height="{card_h}" rx="16" fill="#FFFFFF" stroke="#E2E8F0" stroke-width="2"/>')
        svg.append(f'<rect x="40" y="{y}" width="10" height="{card_h}" rx="5" fill="{color}"/>')
        # editor area
        svg.append(f'<text x="76" y="{y + 40}" font-size="14" fill="#94A3B8" font-weight="700">IN THE EDITOR</text>')
        ty = y + 72
        for line in wrap('… ' + ex['prefix_tail'], 64):
            svg.append(f'<text x="76" y="{ty}" font-size="19" font-family="Menlo, monospace" fill="#1E293B" xml:space="preserve">{esc(line)}</text>'); ty += 28
        if ex['band'] == 'hidden':
            svg.append(f'<text x="76" y="{ty + 4}" font-size="19" fill="#94A3B8" font-style="italic">(no suggestion shown)</text>')
            ty += 40
            svg.append(f'<text x="76" y="{ty}" font-size="15" fill="#64748B">Hidden text: “{esc(ex["text"])}”</text>')
            svg.append(f'<text x="76" y="{ty + 24}" font-size="15" fill="#B91C1C">Author wrote 62176153. ROUGE-L {ex["rougeL_f1"]:.2f}, top 3% of test texts this length; ROUGE-L, BERTScore and BLEURT all ranked it high.</text>')
        else:
            for line in wrap(ex['text'], 64):
                svg.append(f'<text x="76" y="{ty}" font-size="19" font-family="Menlo, monospace" fill="#94A3B8" xml:space="preserve">{esc(line)}</text>')
                for m in re.finditer(r'\S+', line):
                    if any(tok in m.group().casefold() for tok in ex['risky']):
                        x, width = 76 + CHAR * m.start(), CHAR * len(m.group())
                        svg.insert(len(svg) - 1, f'<rect x="{x - 2:.1f}" y="{ty - 20}" width="{width + 4:.1f}" height="27" rx="4" fill="#FDE68A"/>')
                        svg.append(f'<line x1="{x:.1f}" y1="{ty + 5}" x2="{x + width:.1f}" y2="{ty + 5}" stroke="#D97706" stroke-width="2.5"/>')
                ty += 28
        # side panel
        px = 980
        svg.append(f'<line x1="{px - 24}" y1="{y + 24}" x2="{px - 24}" y2="{y + card_h - 24}" stroke="#E2E8F0" stroke-width="2"/>')
        svg.append(f'<rect x="{px}" y="{y + 26}" width="220" height="44" rx="22" fill="{fill}"/>')
        svg.append(f'<circle cx="{px + 26}" cy="{y + 48}" r="8" fill="{color}"/>')
        svg.append(f'<text x="{px + 44}" y="{y + 55}" font-size="20" font-weight="700" fill="{color}">{label} · {round(100 * ex["probe_14b_3582_recalibrated"])}%</text>')
        svg.append(f'<text x="{px}" y="{y + 102}" font-size="16" fill="#334155">Past suggestions in this band:</text>')
        svg.append(f'<text x="{px}" y="{y + 126}" font-size="16" fill="#334155"><tspan font-weight="700">{round(100 * ex["track_record"])}%</tspan> were kept (dev).</text>')
        if ex['risky'] and ex['band'] != 'hidden':
            svg.append(f'<text x="{px}" y="{y + 160}" font-size="16" fill="#B45309">Not in your text so far: {esc(", ".join(ex["risky"]))}</text>')
        verdict = 'Judge: acceptable' if ex['good'] else f'Judge: not acceptable ({ex["error"].replace("_", " ")})'
        svg.append(f'<text x="{px}" y="{y + 200}" font-size="15" fill="#64748B">{esc(verdict)}</text>')
        for j, line in enumerate(wrap('Author: “' + ex['author'] + '”', 52)[:2]):
            svg.append(f'<text x="{px}" y="{y + 222 + 18 * j}" font-size="13" fill="#94A3B8">{esc(line)}</text>')
    svg.append('</svg>')
    path = OUT / 'display-mockup.svg'
    path.write_text('\n'.join(svg), encoding='utf-8')
    if shutil.which('rsvg-convert'):
        subprocess.run(['rsvg-convert', str(path), '-o', str(OUT / 'display-mockup.png')], check=True)


if __name__ == '__main__':
    main()
