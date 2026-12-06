"""Retrieve a dense sentence fragment from any eligible earlier paragraph."""
import argparse
from pathlib import Path
import re
import runpy

from common import digest, read_jsonl, write_json, write_jsonl

retrieval = runpy.run_path(str(Path(__file__).with_name('ms3-retrieve.py')))


def fragment_rows(row, tokenizer, width=2):
    """Create bounded contiguous sentence windows and preserve their provenance."""
    output = []
    for paragraph in sorted(row['context'], key=lambda p: p['paragraph_index']):
        index = paragraph['paragraph_index']
        if not 0 <= index < row['paragraph_index']:
            raise ValueError(f"{row['example_id']}: ineligible paragraph {index}")
        sentences = [s for s in re.split(r'(?<=[.!?])\s+(?=[A-Z0-9(])',
                                           paragraph['text'].strip()) if s]
        if not sentences:
            continue
        actual_width = min(width, len(sentences))
        for start in range(len(sentences) - actual_width + 1):
            snippet = ' '.join(sentences[start:start + actual_width])
            ids = tokenizer.encode(snippet, add_special_tokens=False)
            text = tokenizer.decode(ids[:256], clean_up_tokenization_spaces=False)
            output.append({'paragraph_index': len(output), 'source_paragraph': index,
                           'first_sentence': start, 'sentence_count': actual_width,
                           'text': text})
    return output


def prepare_fragments(row, rank, tokenizer):
    fragments = fragment_rows(row, tokenizer)
    output = retrieval['prepare']({**row, 'context': fragments,
                                   'paragraph_index': len(fragments)},
                                  rank, tokenizer, 1, 256, 2048)
    picked = output['retrieved']
    if picked:
        candidate = fragments[picked[0]['paragraph_index']]
        picked[0].update(paragraph_index=candidate['source_paragraph'],
                         first_sentence=candidate['first_sentence'],
                         sentence_count=candidate['sentence_count'])
    return output


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--inputs', required=True)
    parser.add_argument('--output', required=True)
    parser.add_argument('--device', choices=['cpu', 'cuda'], default='cuda')
    args = parser.parse_args()
    from transformers import AutoTokenizer

    tokenizer = AutoTokenizer.from_pretrained(retrieval['QWEN'], revision=retrieval['QWEN_REVISION'])
    ranker = retrieval['DenseRanker'](args.device)
    prepared = []
    for i, row in enumerate(read_jsonl(args.inputs), 1):
        prepared.append(prepare_fragments(row, ranker, tokenizer))
        if i % 10 == 0:
            print(f'Prepared {i} examples', flush=True)
    write_jsonl(args.output, prepared)
    write_json(args.output + '.retrieval.json', {
        'method': 'dense_fragment', 'sentence_window': 2, 'top_k': 1,
        'context_tokens': 256, 'max_input_tokens': 2048, 'n': len(prepared),
        'input_sha256': digest(args.inputs), 'output_sha256': digest(args.output),
        'script_sha256': digest(__file__), 'dense_model': retrieval['E5'],
        'dense_revision': retrieval['E5_REVISION'], 'tokenizer_revision': retrieval['QWEN_REVISION']})


if __name__ == '__main__':
    main()
