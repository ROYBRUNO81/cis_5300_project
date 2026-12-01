# MS3 retrieval experiments

The query is the current paragraph prefix. Candidates are the earlier paragraphs
in that example's `context` field. The script rejects candidates at or after
the target paragraph and never reads the gold continuation to build prompts.

BM25 uses casefolded word tokens, local paragraph statistics, and configurable
`k1` and `b`. Dense retrieval ranks the same candidates by cosine similarity
using [E5-small-v2](https://huggingface.co/intfloat/e5-small-v2), with its query
and passage prefixes. Selected passages appear in paper order before the
original prefix. Both methods share the same Qwen token budget.

## Run on dev

From the project root, install `requirements-ms2.txt` in the experiment
environment. GPU is recommended for generation. The retrieval step downloads
the Qwen tokenizer and, for dense retrieval, the pinned E5 checkpoint.

```sh
for method in bm25 dense; do
  python ms3-retrieve.py --inputs data/processed/dev.jsonl \
    --output runs/ms3/dev-$method-inputs.jsonl --method "$method" \
    --top-k 1 --context-tokens 256
  python strong-baseline.py --inputs runs/ms3/dev-$method-inputs.jsonl \
    --output runs/ms3/dev-$method-predictions.jsonl --model .models/qwen --device cuda
  python score.py --gold data/processed/dev.jsonl \
    --predictions runs/ms3/dev-$method-predictions.jsonl \
    --bert-model .models/bertscore --device cuda \
    --output runs/ms3/dev-$method-metrics.json
done
```

Use the pinned MS2 weights from `python scripts/download_models.py --output .models`
if they are not already available. Add `--resume` to generation to continue a
matching run. Do not pass the prepared retrieval inputs as scoring gold.

The prepared JSONL keeps the same example IDs and target word counts. Its
`prefix` field contains the entire model input. Each row logs selected paragraph
indices and context token count. The adjacent `.retrieval.json` records settings
and hashes. The unchanged MS2 generator labels all runs `qwen_prefix_only`
internally, so use the retrieval manifest and file names to identify conditions.

## Tune BM25 and compare controls

On dev, first hold top-k and the 256-token budget constant. Sweep
`--k1 0.6, 1.2, 2.0` and `--b 0, 0.5, 0.75` as separate runs with distinct
output paths. Identical prepared prefixes for the same example can share a
generation. Choose by dev ROUGE-L F1, preferring the default on a tie.
If comparing k values, use the same candidates and context budget for each method.

Freeze settings before running on `data/processed/test.jsonl`. Compare with
the saved MS2 prefix-only run and Sheila's random and most recent controls.
For controls, reuse the same `prepare` prompt builder with a ranking function
that returns one score per candidate in the given order. Give all context
conditions the same top-k, context budget, separator, and Qwen decoding settings.
Report ROUGE-L and BERTScore on the same 150 test IDs.

## Colab GPU from VS Code

Open `notebooks/MS3_Retrieval_Colab.ipynb` and select a Google Colab GPU
kernel. It bundles the project scripts and data, deduplicates the dev sweep
before generation, and writes the selected BM25 settings, test scores, and
retrieval records. Run the final export cell and save the notebook with
outputs. In a local terminal at the project root, import the saved results:

```sh
python scripts/import_ms3_colab.py notebooks/MS3_Retrieval_Colab.ipynb
```

Results land in `results/ms3/`. You can export after dev as a checkpoint.
Use `--output` to keep a separate run. The Colab runtime stays connected so
you can verify the transfer before disconnecting.

## Shared settings and top-k follow-up

Use [ms3-config.json](ms3-config.json) as the shared configuration. In
`notebooks/MS3_TopK_Colab.ipynb`, BM25 holds k1 and b fixed and compares
top-1, top-2, and top-3 on dev within the same 256-token budget. Share
`dev-selection.json` with Sheila before running the test comparison.
BM25, dense, random, and recent should all use its selected passage count.
Use the same prompt assembly and log the actual context length. Random
selects distinct passages reproducibly with seed 5300, and recent selects
the last k eligible passages. Put either selection in original paper order.

This test run is a follow-up to the already reported top-1 MS3 results.
To keep both runs locally, save the executed notebook and import with:

```sh
python scripts/import_ms3_colab.py notebooks/MS3_TopK_Colab.ipynb --output results/ms3-topk
```
