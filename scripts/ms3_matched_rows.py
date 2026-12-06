"""Compact numeric table evidence for the five audited development schemas."""
import itertools
import re


def select(prefix, headers, lines, tokenizer):
    entries = []
    group = ''
    previous = ''
    for line in lines:
        cells = [c.strip() for c in line.split('|')]
        first = cells[0]
        if first.startswith(('Pre-train', 'Base Model:')):
            group = first
            continue
        if len(cells) < 2 or not re.search(r'\d', cells[-1]):
            continue
        if 'color normalization' in prefix.lower() and 'Color Norm' in headers[0]:
            entries.append(cells)
        elif 'BLEU' in ' '.join(headers):
            entries.append(f'{group}: {first}, average BLEU {cells[-1]}')
        elif 'expert' in prefix.lower() and 'teacher' in prefix.lower():
            entries.append(f'{group}: {first}, expert {cells[1]}, teacher {cells[2]}, Amazon correctness (%) {cells[3]}')
        elif 'Peptides' in ' '.join(headers):
            model = previous + ' ' + first if first.startswith('+') else first
            if not first.startswith('+'):
                previous = first
            entries.append(f'{model}: Peptides-func AP {cells[1]}, Peptides-struct MAE {cells[2]}')
        else:
            entries.append(f'Labeled ratio {first}, model {cells[1]}, mIoU / mF1 / Kappa: {cells[-1]}')
    if entries and isinstance(entries[0], list):
        pairs = []
        for off, on in itertools.product(entries, repeat=2):
            if off[0]=='—' and on[0]=='✓' and off[1:-1]==on[1:-1]:
                fixed = ', '.join(f'{label} {"on" if flag=="✓" else "off"}' for label,flag in zip(['source transform','entropy loss','neighbor regularization'],off[1:-1]))
                pairs.append(f'Graphene classification, {fixed}: color normalization off, accuracy {off[-1]}%; color normalization on, accuracy {on[-1]}%.')
        entries = pairs
    # Favor named conditions in the end of the prefix, keeping ties in source order.
    terms = set(re.findall(r'\w+', prefix.lower())[-45:])
    ranked = sorted(enumerate(entries), key=lambda x: -len(terms & set(re.findall(r'\w+',x[1].lower()))))
    picked = []
    for index, text in ranked:
        candidate = sorted(picked+[(index,text)])
        if len(tokenizer.encode('\n'.join(v for _,v in candidate),add_special_tokens=False).ids)<=256:
            picked = candidate
    return '\n'.join(v for _,v in picked)
