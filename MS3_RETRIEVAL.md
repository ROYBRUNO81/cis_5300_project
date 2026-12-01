# MS3 handoff: retrieval for scientific paragraph completion

## What to submit

MS3 needs one extension, its empirical evaluation in a report of at most
one page, the extension code, Markdown usage instructions, and a link to
draft Google Slides with presenter notes. The work on this branch is the
retrieval extension. The slides draft is in
[report/MS3_draft_slides.pptx](report/MS3_draft_slides.pptx).
Bruno can use the report text and table below to finish the hand-in.
Sheila will add her control results separately. Leave any unmeasured row
blank until its run is available.

## Submission checklist

| Requirement | Owner and status |
|---|---|
| Implement one extension to the MS2 baseline | **Hansheng: complete.** BM25 and dense retrieval are two passage selectors within the same retrieval extension. Both use the frozen Qwen baseline. |
| Evaluate the extension and supply the results | **Hansheng: complete.** Both retrieval methods have predictions, retrieval records, and ROUGE-L and BERTScore on the same 150 test IDs. Three groups of alternatives and their outcomes are documented below. |
| Submit code and usage Markdown | **Hansheng: ready for team submission.** The branch contains the extension scripts, runnable notebooks, shared settings, and this guide. The code map says which files are required for the main run and which reproduce follow-ups. |
| Add random and most recent controls | **Sheila: team handoff pending.** The table includes our measured recent control. Add Sheila's separately reproduced controls and provenance when available. The random row remains pending. |
| Submit the report, at most one page | **Bruno: final PDF pending.** Use the three-sentence draft and empirical table below. Add the final control results and check the page count before submission. |
| Submit a Google Slides link with presenter notes | **Bruno: link and final slides pending.** The six-slide PPTX draft has notes on all six slides and opens with a real example before defining the task. Replace the pending-results slide and verify the Google Slides sharing link and notes after import. |

Audit of the pushed files: the two main retrieval conditions cover exactly
the same 150 IDs as the original gold split, use only earlier paragraphs,
and stay within the 256-token context cap. BM25 ROUGE-L was independently
recomputed from its saved predictions (0.2483089859). Saved per-example
BERTScore values reproduce the reported aggregates. The notebook schemas,
Python syntax, and local links were checked. This audit does not rerun
GPU inference or submit the team's deliverables.

### Report text (three sentences)

We extend the frozen Qwen2.5-1.5B baseline by selecting an earlier paragraph
from the same paper and prepending it to the unfinished paragraph prefix.
We compare BM25 and dense retrieval using the same one-passage and
256-token context budget, and use prefix only and recent or random context
as controls. On 150 test examples, BM25 raised ROUGE-L F1 from 0.2262 to
0.2483, while the smaller BERTScore gain was inconclusive in a paired
bootstrap by paper.

| Test condition | ROUGE-L F1 | BERTScore F1 | Source |
|---|---:|---:|---|
| Prefix-only Qwen, MS2 | 0.2262 | 0.7865 | [saved MS2 scores](results/strong-test-metrics.json) |
| **BM25 top-1** | **0.2483** | 0.7924 | [original MS3 comparison](results/ms3/test-summary.csv) |
| E5 dense top-1 | 0.2454 | **0.7929** | [original MS3 comparison](results/ms3/test-summary.csv) |
| Most recent top-1 | 0.2354 | 0.7905 | [our matched follow-up](results/ms3-hybrid/test-summary.csv) |
| Seeded random top-1 | Pending | Pending | Sheila's control |

Use the immediate paragraph prefix and one retrieved passage as the
opening slides example. Then define the 10-, 30-, and 60-word prediction
task, explain the scientific writing motivation, and connect the
experiment to language modeling, information retrieval, and evaluation.
Use the table to show the lexical gain and why the semantic result is
less certain. The MS2 trained trigram baseline was 0.1079 ROUGE-L and
0.7137 BERTScore. Confirm that the Google Slides link is accessible and
that every slide has speaker notes before submitting.

## Design choices

- **Data and retrieval boundary.** Use the existing paper-disjoint splits:
  1,182 train, 150 dev, and 150 test examples. The query is the current
  paragraph prefix. Candidates come only from its saved earlier
  paragraphs in the same paper. The target paragraph and later text are
  excluded; the true continuation is used only for evaluation or for
  labeling candidates on training papers.
- **Retrievers.** BM25 uses casefolded word tokens, unique query terms,
  positive IDF, and statistics computed over the eligible paragraphs for
  each example. Use k1=1.2 and b=0.75. Dense uses frozen E5-small-v2 with
  its query and passage tags, masked mean pooling, and cosine similarity.
  Ties favor the more recent passage. Most recent selects the last
  eligible passage. The planned random control uses seed 5300 and samples
  distinct eligible passages.
- **Prompt and budget.** Use one passage under a shared 256-token Qwen
  cap. Multiple passages, when tested, share that cap and appear in
  original paper order. Join passages with two newlines and put the
  unmodified prefix last after another two newlines. There is no chat
  template or instruction. Store selected paragraph indices and actual
  context length. The cap is a maximum, so short passages may use less.
- **Generation.** Frozen Qwen2.5-1.5B Base, pinned revision from
  [ms3-config.json](ms3-config.json), 2,048 input tokens, up to 256 new
  tokens, greedy decoding, one beam, seed 5300. Use the MS2 word stopping
  and trimming logic and keep short predictions in evaluation.
- **Evaluation.** Use identical example IDs and the MS2 scorer.
  Report stemmed ROUGE-L F1 and BERTScore F1 with pinned DistilBERT,
  five layers, no IDF weighting and no baseline rescaling. Choose
  retrieval settings by dev ROUGE-L before evaluation. Comparisons
  made after reviewing the original test results are labeled follow-ups.
  Neither metric measures factual correctness directly.
- **Reproducibility.** Store model revisions, input hashes, predictions,
  per-example scores, and retrieval metadata with each run. Use paired
  bootstrap resampling by paper for differences. On the original test
  comparison, BM25's ROUGE-L gain over prefix only was +0.0221, with a
  95% interval of [+0.0062, +0.0387]. Its BERTScore gain was +0.0060,
  with an interval of [-0.0008, +0.0126]. BM25 and dense did not show a
  clear difference from each other.

## Three alternative directions and what we learned

1. **Change how much or how recent the context is.** The nine-setting
   BM25 dev sweep chose the defaults. With a fixed 256-token cap, one,
   two, and three passages scored 0.2168, 0.2075, and 0.1936 dev ROUGE-L.
   Pure recent scored 0.2003 on dev. Among the 25%, 50%, and 75% recency
   rank blends, 25% won at 0.2069 but remained below pure BM25. On test,
   the chosen blend reached 0.2380 ROUGE-L and 0.7903 BERTScore. Keeping
   the same BM25 paragraph and extracting one, two, or three contiguous
   sentences also underperformed the paragraph (0.1952, 0.1986, 0.2028).
   These tests favor one intact paragraph under our budget.
   [Top-k](results/ms3-topk/dev-selection.json) ·
   [Recency](results/ms3-hybrid/dev-selection.json) ·
   [Windows](results/ms3-windows/dev-selection.json)
2. **Train a passage selector using Qwen's likelihood.** For 150 examples
   from 30 training papers, label the union of BM25 top-3 and E5 top-3 by
   teacher-forced mean target-token log probability gain over no context.
   A ridge regressor picks one passage if its predicted gain exceeds zero.
   It retrieved on all 150 dev examples and scored 0.2169 ROUGE-L and
   0.7874 BERTScore compared with BM25's 0.2168 and 0.7851. The paired
   BERTScore interval for the difference crossed zero. On the same five
   paper folds, a pairwise ranker with word-overlap, novelty, and acronym
   features averaged +0.2098 nats per target token versus +0.2323 for
   BM25. Raw MiniLM averaged +0.2245 and its calibrated version +0.2159.
   Neither passed the teacher gate for a generation run. The +0.3509
   teacher oracle uses the true continuation, so it shows shortlist
   headroom rather than a deployable score.
   [Utility](results/ms3-utility/dev-summary.json) ·
   [Pairwise](results/ms3-utility/pairwise-cv.json) ·
   [MiniLM](results/ms3-cross-encoder/cross-encoder-cv.json)
3. **Change the query or the generator.** Draft-guided BM25 appended the
   first ten words of the saved prefix-only prediction to the search query
   and kept the draft out of the generation prompt. It changed 19 of 150
   prompts, reusing outputs for the other 131. Dev scores fell to
   0.2146 ROUGE-L and 0.7841 BERTScore, with both paired intervals
   including zero. Separately, a 4-bit Qwen2.5-7B Base follow-up used
   byte-identical BM25 inputs and reached 0.2261 ROUGE-L and 0.7873
   BERTScore on dev. It changed both checkpoint size and precision
   and gave a small gain, so keep 1.5B for the MS3 method.
   [Draft query](results/ms3-draft/dev-summary.json) ·
   [7B follow-up](results/ms3-generator-7b/dev-summary.json)

## Code map

For the main MS3 result, follow the three steps in order: prepare prompts with
`ms3-retrieve.py`, generate with `strong-baseline.py`, and evaluate with
`score.py`. The other MS3 scripts reproduce follow-up experiments.

| File | What it does |
|---|---|
| [ms3-config.json](ms3-config.json) | Records shared settings for the team runs: model revisions, passage count sweep, context cap, decoding, and scorer. |
| [ms3-retrieve.py](ms3-retrieve.py) | Ranks earlier paragraphs with BM25, E5 cosine similarity, recency, or a blend of BM25 and recency. It also supports extracting sentence windows from the selected paragraph. It writes generation inputs and a retrieval manifest with settings and hashes. |
| [strong-baseline.py](strong-baseline.py) | Loads frozen Qwen and generates a continuation for each input. The input can be just the prefix or a prepared prompt with context. It applies the original word stopping and trimming rules, writes predictions and run metadata, and can resume a matching run. |
| [score.py](score.py) | Matches predictions to the original gold records by example ID and computes ROUGE-L, BERTScore, length statistics, and breakdowns. Use the original split as gold. |
| [common.py](common.py) | Shared JSON and JSONL readers and writers, file hashing, input-only field selection, and evaluation helpers. |
| [ms3-utility.py](ms3-utility.py) | Labels the union of BM25 and dense candidates on training papers using frozen Qwen's target-token log probability gain over prefix only. It fits a ridge ranker and can apply it to new papers using inference features alone. |
| [ms3-pairwise.py](ms3-pairwise.py) | Reuses the saved teacher labels to learn which of two candidates is more useful for the same example. It adds overlap, novelty, and acronym features and writes five-fold, paper-disjoint comparisons against BM25 and the oracle. |
| [ms3-cross-encoder.py](ms3-cross-encoder.py) | Scores the actual prefix and candidate text together with frozen MiniLM and adds that score to the pairwise ranker. It writes paper-fold results and only permits the calibrated ranker to prepare generation inputs if it beats BM25 on held-out teacher utility. |
| [ms3-draft.py](ms3-draft.py) | Takes the first ten words of the saved prefix-only prediction and adds them to the BM25 search query. It writes matched plain and draft-guided prompts plus a file containing only examples that need regeneration. |
| [scripts/import_ms3_colab.py](scripts/import_ms3_colab.py) | Checks the checksum of the results archive in a saved notebook output and imports its JSON, JSONL, and CSV files into a local results folder. It refuses to overwrite different files. |

The inherited [dataset builder](scripts/build_dataset.py),
[paper downloader](scripts/download_papers.py), and
[model downloader](scripts/download_models.py) are setup utilities.
The supplied notebooks bundle their input splits and fetch pinned model
revisions, so the main Colab runs can start from the checked-in data.

## How to run

Use a fresh Python environment and the MS2 requirements. Run from the
repository root. The weights are downloadable and do not belong in Git.

```sh
python -m pip install -r requirements-ms2.txt
python -c "from huggingface_hub import snapshot_download; snapshot_download('Qwen/Qwen2.5-1.5B', revision='8faed761d45a263340a0528343f099c05c9a4323', local_dir='.models/qwen', allow_patterns=['*.json','*.safetensors','merges.txt']); snapshot_download('distilbert/distilbert-base-uncased', revision='12040accade4e8a0f71eabdb258fecc2e7e948be', local_dir='.models/bertscore', allow_patterns=['*.json','*.safetensors','vocab.txt'])"
for method in bm25 dense recent; do
  python ms3-retrieve.py --inputs data/processed/dev.jsonl \
    --output runs/ms3/dev-$method-inputs.jsonl --method "$method" \
    --top-k 1 --context-tokens 256
  python strong-baseline.py --inputs runs/ms3/dev-$method-inputs.jsonl \
    --output runs/ms3/dev-$method-predictions.jsonl \
    --model .models/qwen --revision 8faed761d45a263340a0528343f099c05c9a4323 --device cuda
  python score.py --gold data/processed/dev.jsonl \
    --predictions runs/ms3/dev-$method-predictions.jsonl \
    --bert-model .models/bertscore --bert-layers 5 --device cuda \
    --output runs/ms3/dev-$method-metrics.json
done
```

Use the original dataset as scoring gold. The prepared input JSONL uses
`prefix` for the full model input. The unchanged MS2 generator labels
runs internally as `qwen_prefix_only`; identify retrieval conditions by
the file names and adjacent retrieval manifests. Pass `--resume` to
generation to continue a matching run. Use `--recency-weight` with
`--method hybrid` or `--window-size` with BM25 for the follow-ups.
`ms3-utility.py`, `ms3-pairwise.py`, `ms3-cross-encoder.py`, and
`ms3-draft.py` reproduce the other experiments.

For Colab in VS Code, open a notebook, choose a Colab GPU, run in order,
and save with outputs. Export and import locally as follows:

| Notebook | Local output folder |
|---|---|
| [Top-k](notebooks/MS3_TopK_Colab.ipynb) | `results/ms3-topk` |
| [Cross encoder](notebooks/MS3_Cross_Encoder_Colab.ipynb) | `results/ms3-cross-encoder` |
| [Draft guided](notebooks/MS3_Draft_Guided_Colab.ipynb) | `results/ms3-draft` |
| [7B generator](notebooks/MS3_Generator_7B_Colab.ipynb) | `results/ms3-generator-7b` |

```sh
python scripts/import_ms3_colab.py notebooks/MS3_TopK_Colab.ipynb --output results/ms3-topk
```

Choose a new output folder for a rerun if its files differ from the
checked-in results. Use the linked summaries as the source of measured
numbers, and add Sheila's results with their original artifacts when
ready.
