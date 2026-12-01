"""Prepare matched BM25 and draft-guided prompts from saved prefix-only drafts."""
import argparse
from pathlib import Path
import runpy

from common import digest, read_jsonl, write_json, write_jsonl

retrieval = runpy.run_path(str(Path(__file__).with_name('ms3-retrieve.py')))


def prepare_pairs(rows, drafts, tokenizer):
    if set(drafts) != {row['example_id'] for row in rows}:
        raise ValueError('Draft IDs must exactly match the evaluation split')
    original, expanded = [], []
    for row in rows:
        draft = ' '.join(drafts[row['example_id']].split()[:10])

        def rank(query, passages):
            return retrieval['bm25'](query, passages, 1.2, 0.75)

        def rank_with_draft(query, passages):
            return rank(f'{query}\n{draft}', passages)

        original.append(retrieval['prepare'](row, rank, tokenizer, 1, 256, 2048))
        expanded.append(retrieval['prepare'](row, rank_with_draft, tokenizer, 1, 256, 2048))
    return original, expanded


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--inputs', required=True)
    parser.add_argument('--drafts', required=True)
    parser.add_argument('--output-dir', type=Path, required=True)
    args = parser.parse_args()
    from transformers import AutoTokenizer

    tokenizer = AutoTokenizer.from_pretrained(retrieval['QWEN'], revision=retrieval['QWEN_REVISION'])
    drafts = {row['example_id']: row['prediction'] for row in read_jsonl(args.drafts)}
    baseline, expanded = prepare_pairs(read_jsonl(args.inputs), drafts, tokenizer)
    changed = [b for a, b in zip(baseline, expanded) if a['prefix'] != b['prefix']]
    for name, rows in [('bm25-inputs', baseline), ('draft-inputs', expanded), ('changed-inputs', changed)]:
        write_jsonl(args.output_dir / f'{name}.jsonl', rows)
    metadata = {'n': len(baseline), 'changed_prompts': len(changed), 'draft_words': 10,
                'input_sha256': digest(args.inputs), 'drafts_sha256': digest(args.drafts),
                'tokenizer_revision': retrieval['QWEN_REVISION']}
    write_json(args.output_dir / 'draft-preparation.json', metadata)
    print(metadata)


if __name__ == '__main__':
    main()
