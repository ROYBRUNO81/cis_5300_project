"""Word-level uncertainty: highlight the words the model itself is unsure of, using its own samples (CPU, stdlib).

The risky-word rule (Extension 7) only flags numbers and names missing from the source, so it can't see a wrong claim
made of ordinary words. Here a word is uncertain if the system rarely says it again when asked several times: in the
spirit of SelfCheckGPT (Manakul et al., 2023) and semantic entropy (Farquhar et al., 2024), but per word so it can be
shown to the writer.

Fixed before looking at any result:
  * Samples: the 8 saved samples per request from the final system (temperature 0.7, results/ms4-lowconf).
    For a text of k shown words, each sample is cut to its first k + 5 words.
  * A content word (not a stop word, 3+ characters) is *unsupported* if it appears in at most 1 of the 8 samples and
    nowhere in the prefix or retrieved passage (copying the source is not a guess).
  * A text is flagged if it has at least one unsupported word. We also report the share of its content words that are
    unsupported, as a text-level score.
  * Same checks as the risky-word rule, on the same 554 texts: are flagged texts less often acceptable, does the
    judge's note name the highlighted word more often than a random content word, and does it catch rejected texts the
    risky-word rule misses? Labels: Opus (main), Sonnet and GPT.

    python scripts/analyze_ms4_word_uncertainty.py
"""
import csv
import json
from pathlib import Path
import re
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT / 'scripts'), str(ROOT)]
from common import mean, write_json
from explore_ms4_low_confidence import STOP, interval

OUT = ROOT / 'results/ms4-display'
first = lambda text, k: ' '.join(text.split()[:k])
norm = lambda w: re.sub(r'^\W+|\W+$', '', w).casefold()


def content(text):
    return [w for w in (norm(x) for x in text.split()) if len(w) >= 3 and w not in STOP and not w.isdigit()]


def auroc_within(rows, key, judge):
    wins = pairs = 0.0
    for k in {r['k'] for r in rows}:
        pos = [r[key] for r in rows if r['k'] == k and r[judge]]
        neg = [r[key] for r in rows if r['k'] == k and not r[judge]]
        wins += sum((p > n) + 0.5 * (p == n) for p in pos for n in neg); pairs += len(pos) * len(neg)
    return wins / pairs if pairs else float('nan')


def labels(split, tag=''):
    with (ROOT / f'results/ms4-cuts/{split}-labels{tag}.csv').open(encoding='utf-8-sig') as f:
        return {(r['example_id'], int(r['words'])): r for r in csv.DictReader(f)}


def main():
    risky = {(t['split'], t['id'], t['k']): t['risky'] for t in map(json.loads, (OUT / 'risky-words.jsonl').read_text(encoding='utf-8').splitlines())}
    texts = []
    for split in ('dev', 'test'):
        with (ROOT / f'results/ms4-labels/ai-{split}-150.csv').open(encoding='utf-8-sig') as f:
            sheet = {r['example_id']: r for r in csv.DictReader(f)}
        samples = {json.loads(l)['example_id']: json.loads(l)['samples'] for l in (ROOT / f'results/ms4-lowconf/{split}-samples.jsonl').read_text().splitlines()}
        opus, sonnet, gpt = labels(split), labels(split, '-sonnet'), labels(split, '-gpt')
        for (e, k), lab in opus.items():
            r = sheet[e]
            shown = first(r['model_continuation'], k)
            source = set(content(r['prefix'] + ' ' + r['retrieved_passage']))
            pools = [set(content(first(s['text'], k + 5))) for s in samples[e]]
            words = content(shown)
            support = {w: sum(w in p for p in pools) for w in set(words)}
            unsupported = sorted(w for w in set(words) if support[w] <= 1 and w not in source)
            strict = sorted(w for w in set(words) if support[w] == 0 and w not in source)  # exploratory, added after seeing the main rule
            texts.append({'split': split, 'id': e, 'paper': e.rsplit(':', 1)[0], 'k': k, 'shown': shown,
                          'opus': float(lab['acceptable']), 'sonnet': float(sonnet[e, k]['acceptable']), 'gpt': float(gpt[e, k]['acceptable']),
                          'error': lab['error_type'], 'note': lab['notes'], 'unsupported': unsupported,
                          'unsupported_share': len([w for w in words if w in unsupported]) / len(words) if words else 0.0,
                          'risky': risky[split, e, k], 'words': words, 'strict': strict})
    for t in texts:
        t['score'] = -t['unsupported_share']  # higher = more confident, for AUROC
        t['flag'] = bool(t['unsupported'])
        t['either'] = bool(t['unsupported'] or t['risky'])
    report = {'n_texts': len(texts)}
    for rule in ('flag', 'risky', 'either'):
        on = [t for t in texts if (t[rule] if rule != 'risky' else bool(t['risky']))]
        off = [t for t in texts if not (t[rule] if rule != 'risky' else bool(t['risky']))]
        report[rule] = {'flagged_share': len(on) / len(texts),
                        'acceptable_flagged': {j: mean([t[j] for t in on]) for j in ('opus', 'sonnet', 'gpt')},
                        'acceptable_not_flagged': {j: mean([t[j] for t in off]) for j in ('opus', 'sonnet', 'gpt')},
                        'difference_ci95_opus': interval(texts, lambda s, rule=rule: mean([t['opus'] for t in s if (t[rule] if rule != 'risky' else t['risky'])])
                                                         - mean([t['opus'] for t in s if not (t[rule] if rule != 'risky' else t['risky'])])),
                        'share_of_rejected_caught': mean([float(bool(t[rule] if rule != 'risky' else t['risky'])) for t in texts if not t['opus']]),
                        'share_of_accepted_flagged': mean([float(bool(t[rule] if rule != 'risky' else t['risky'])) for t in texts if t['opus']])}
    # Does it catch what the risky-word rule misses?
    missed = [t for t in texts if not t['opus'] and not t['risky']]
    report['rejected_without_risky_flag'] = {'n': len(missed), 'caught_by_sample_rule': mean([float(t['flag']) for t in missed]),
                                             'error_types': {e: sum(t['error'] == e for t in missed) for e in sorted({t['error'] for t in missed})}}
    # Is the highlighted word the one the judge blames?
    bad = [t for t in texts if not t['opus'] and t['unsupported'] and t['note']]
    report['highlight_named_in_judge_note'] = {
        'n_texts': len(bad), 'highlighted_word_named': mean([mean([w in t['note'].casefold() for w in t['unsupported']]) for t in bad]),
        'random_content_word_named': mean([mean([w in t['note'].casefold() for w in set(t['words'])]) for t in bad if t['words']]),
        'texts_where_any_highlight_named': mean([any(w in t['note'].casefold() for w in t['unsupported']) for t in bad])}
    # As a text-level score: share of unsupported content words (fewer = better), AUROC within length
    report['text_score_auroc_same_length'] = {s: {j: auroc_within([t for t in texts if t['split'] == s], 'score', j) for j in ('opus', 'sonnet', 'gpt')} for s in ('dev', 'test')}
    report['mean_highlighted_words'] = {'per_flagged_text': mean([len(t['unsupported']) for t in texts if t['flag']]),
                                        'per_content_word': mean([len(t['unsupported']) / max(len(set(t['words'])), 1) for t in texts])}
    report['examples'] = [{k: t[k] for k in ('split', 'id', 'k', 'shown', 'unsupported', 'risky', 'opus', 'error', 'note')}
                          for t in sorted([t for t in texts if t['split'] == 'test' and not t['opus'] and t['unsupported'] and not t['risky']
                                           and any(w in t['note'].casefold() for w in t['unsupported'])], key=lambda t: (t['k'], t['id']))[:4]]
    on = [t for t in texts if t['strict']]
    report['exploratory_word_in_no_sample'] = {
        'flagged_share': len(on) / len(texts), 'acceptable_flagged': mean([t['opus'] for t in on]),
        'acceptable_not_flagged': mean([t['opus'] for t in texts if not t['strict']]),
        'share_of_accepted_flagged': mean([float(bool(t['strict'])) for t in texts if t['opus']]),
        'highlighted_word_named': mean([mean([w in t['note'].casefold() for w in t['strict']]) for t in on if not t['opus'] and t['note']]),
        'random_content_word_named': mean([mean([w in t['note'].casefold() for w in set(t['words'])]) for t in on if not t['opus'] and t['note'] and t['words']])}
    write_json(OUT / 'word-uncertainty.json', report)
    print(json.dumps({k: v for k, v in report.items()}, indent=1))


if __name__ == '__main__':
    main()
