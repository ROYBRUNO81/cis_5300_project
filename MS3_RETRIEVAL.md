# MS3 handoff: retrieval for scientific paragraph completion

## Bruno’s report and slide notes

Our task is to complete an unfinished scientific paragraph. With the same frozen Qwen 1.5B on 150 test continuations, adding the top BM25 paragraph raised ROUGE-L F1 from 0.2262 to 0.2483. BERTScore F1 rose from 0.7865 to 0.7924, with a paired interval that includes zero. Use the test comparison for overall performance and the development analyses below to explain specific successes and failures.

* **What was missing?** In the [claim audit](results/ms3-fragment-semantic-audit/ai-audit/README.md), a single AI reviewer scored one continuation per paper. Across the 21 scorable nonpilot dev papers, mean claim recall was 13.9% with prefix only and 25.0% with BM25. This is exploratory evidence.
* **Would deeper retrieval fix it?** Among 27 claims both missing from the top paragraph and omitted by Qwen, the [expanded search](results/ms3-shortlist-audit/README.md) found complete support for one in the top three and three in the top five. Searching all 475 eligible earlier paragraphs yielded the same three. Some details may occur in source tables or figures.
* **Would better evidence presentation help?** Five of 150 dev prefixes explicitly referenced an eligible earlier table. In the [matched-row comparison](notebooks/archive/MS3_Matched_Table_Colab.ipynb), labeling which settings were fixed helped 1.5B correctly attribute a graphene accuracy change from 73.5% to 79.7% to color normalization. The next sentence still reversed the transformation direction. Other examples missed comparators or listed scores without expressing the finding. Table row selection was tailored to these dev schemas. Treat graphene as a worked example, with performance across unseen tables still open.
* **Reproduction.** The saved notebooks include outputs. To rebuild the shortlist contexts and obtain the pinned tokenizer, run `python scripts/audit_ms3_shortlist.py` before `python scripts/prepare_ms3_table_comparison.py --matched` from the repository root.

### Extension 2 confidence preview

Calibration belongs under confidence. Run `python scripts/ms3_confidence_preview.py` to reproduce an exploratory check on 150 saved BM25 development continuations from 30 papers. Spearman correlation between mean generated token probability and continuation quality was 0.186 for ROUGE-L and 0.116 for BERTScore. Higher confidence weakly ranked better outputs. These correlations measure ranking. To measure calibration, first define a success event (for example, preserving a reference claim without contradiction), fit a probability mapping on separate papers, and evaluate reliability and Brier score on held-out papers. The current claim audit is small and AI-rated. Keep this preview separate from the MS3 retrieval result.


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
| Add random and most recent controls | **Sheila: complete.** Seeded random and most recent were both run on the same 150 test IDs with [the controls notebook](notebooks/archive/MS3_Controls_Colab.ipynb). Predictions, scores, and retrieval records are in `results/ms3-controls/`. The recent rerun reproduces the earlier 0.2354 ROUGE-L and selects identical passages. |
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
| Seeded random top-1 | 0.2264 | 0.7884 | [Sheila's controls](results/ms3-controls/test-summary.csv) |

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
| [Controls](notebooks/archive/MS3_Controls_Colab.ipynb) | `results/ms3-controls` |
| [Top-k](notebooks/archive/MS3_TopK_Colab.ipynb) | `results/ms3-topk` |
| [Cross encoder](notebooks/archive/MS3_Cross_Encoder_Colab.ipynb) | `results/ms3-cross-encoder` |
| [Draft guided](notebooks/archive/MS3_Draft_Guided_Colab.ipynb) | `results/ms3-draft` |
| [7B generator](notebooks/archive/MS3_Generator_7B_Colab.ipynb) | `results/ms3-generator-7b` |

```sh
python scripts/import_ms3_colab.py notebooks/archive/MS3_TopK_Colab.ipynb --output results/ms3-topk
```

Choose a new output folder for a rerun if its files differ from the
checked-in results. Use the linked summaries as the source of measured
numbers, and add Sheila's results with their original artifacts when
ready.

## Semantic evaluation plan and first-pass audit

**Research question.** Does adding earlier text preserve the scientific
content that the author actually discusses next? Treat zero paired gain
over prefix only as the null, with harm as a possible outcome. Compare
BM25 with recent and random context as well: a gain over prefix only
alone does not isolate the value of retrieval relevance.

### What to measure

We adapt [RoSE's atomic content units](https://arxiv.org/abs/2212.07981)
to scientific continuation. Decompose the gold continuation into short,
checkable propositions before seeing predictions. Preserve the experiment
or entity, comparison, metric, direction, and qualifying condition when
they matter. For example, “method A outperformed B on long inputs” needs
the right methods, direction, and setting. Do not count repeated prefix
content or an unfinished clause that makes no checkable claim. Mark
references with no scorable unit and report how many were excluded.

1. **Primary: gold content preservation.** Label each numbered gold unit
   preserved, omitted, or contradicted. Accept paraphrases. Count a
   materially incomplete unit as omitted and explain which detail is
   missing. Per-example recall is preserved units divided by scorable
   gold units. Average across examples with scorable units.
2. **Secondary: contradictions and additions.** Report the fraction of
   outputs that contradict at least one gold unit. For novel scientific
   claims, label whether the prefix and author text available before the
   cut support, refute, or provide insufficient evidence for the claim.
   Record the evidence span. Lack of evidence is not proof of falsity.
   Inspired by [FActScore](https://aclanthology.org/2023.emnlp-main.741/)
   and [SciFact](https://aclanthology.org/2020.emnlp-main.609/); this is
   a task-specific audit, not an implementation of either benchmark.
3. **Diagnostic: where the failure happened.** Before unblinding, label
   each gold unit as available from the prefix, available in an earlier
   paragraph, or not found in available text. After unblinding, check
   whether the actual retrieved excerpt contained the evidence. This
   distinguishes a retrieval miss, evidence that was ignored or distorted,
   and a reference detail that earlier text did not make inferable.
   Record “unclear” if evidence cannot be adjudicated.

### How to run the audit

Use one fixed example per test paper (30 papers, including all domains),
picked with a seed-5300 SHA-256 ordering of example IDs. Score the same
examples for all methods; the baseline set is prefix only, BM25, dense,
and recent. Add the seeded random control on the same IDs when it is
available. Record the reference units in the gold sheet first, then score
from the blinded sheet. Do not distribute the key to raters until their
labels are locked. Have a second rater independently score the same six
examples across all methods; report raw agreement and adjudicate
disagreements. Report counts, recall, contradiction rate, and paired
95% paper-bootstrap intervals for BM25 versus prefix only and the context
controls. Keep evidence availability breakdowns exploratory, with
denominators. We already inspected aggregate test results, so label this
a retrospective audit.

```sh
python scripts/prepare_ms3_semantic_audit.py --output results/ms3-semantic-audit
```

The folder contains the reference worksheet, 120 blinded candidates,
and a separate key. For independent confirmation, raters should score
the 24 papers outside the six-example pilot before seeing the notes
below, or explicitly mark pilot overlap when reporting reliability.

### Six-example pilot, qualitative and unblinded

We inspected the two seed-ordered papers per domain, using saved
predictions and the selected BM25 passages. This is rubric development
by one reader, not a blinded estimate of any system's performance.
Dollar amounts, citations, and other numbers are only scored when
they are part of a scientific claim. Missing literal wording in earlier
paragraphs is an evidence lead, not an adjudicated absence.

| Example | What the reference emphasizes | What we observed |
|---|---|---|
| `2311.04391:3` | 3DiffTection beats DreamTeacher at both resolutions, with separate reported gains. | All four outputs substitute a different comparator. BM25 uses 3D-PointNet and a 1.2% claim. The selected paragraph discusses datasets and mentions DreamTeacher, but the exact 6.02 and 7.61 gains were not found by literal search in the earlier paragraphs. BM25 ROUGE-L still rises from 0.202 to 0.215. Check excerpt visibility and whether the result was inferable before treating it as a retrieval failure. |
| `2206.09068:0` | Assign clustered images to individual subspace learners and repeat on a schedule and when learners are added. | The outputs preserve the broad idea of subspaces but omit the assignment and its schedule. BM25 and dense give identical text and introduce a different thread about concatenating embeddings and benchmark datasets. The selected BM25 paragraph discusses related work on subspaces, a candidate for the wrong-evidence category. |
| `2202.04770:4` | Refine time-series representations by fusing and squeezing. | BM25 and dense preserve the main operation with “fusion-and-squeeze.” Prefix and recent preserve fusion but omit squeezing. This is a case where the lexical and semantic scores move in the same direction: BM25 BERTScore rises from 0.790 to 0.854. |
| `2402.03750:0` | The spatial graph describes similarity in **temporal patterns** between nodes. | All four say it captures spatial relationships. This misses the paper’s specific definition even though prefix and BM25 each score about 0.854 BERTScore. |
| `2504.06669:2` | Backdoor papers expressed the most **concern about misuse**. | BM25 and dense switch the measured quantity to how **common** attacks are. BERTScore rises from about 0.840 to 0.870 despite losing the main finding. The retrieved paragraph describes the survey search procedure rather than the finding. |
| `2509.09729:4` | The reproduction uses a linear mapper, mT5 backbone, modality/task flags, and no additional code. | The recent output names a linear projection and mT5. BM25 mentions generic settings and adds a custom script, which conflicts with the reference's no-extra-code claim. BM25 BERTScore rises from 0.759 to 0.811 over prefix only. The selected paragraph lists configuration categories, a plausible cue for the generic continuation. |

### Next experiment decision

The pilot establishes that a higher overlap score can coexist with wrong
scientific content. It does not establish which failure category dominates
or that retrieval is better or worse on the new metric. Complete the
blinded audit first. If gold evidence often exists outside the chosen
paragraph, try semantic retrieval over short fragments from **all**
eligible earlier paragraphs. Keep Qwen, one returned fragment, and the
256-token cap fixed. This differs from sentence windows restricted to one
BM25 paragraph. If excerpts already contain evidence that gets distorted,
test evidence presentation instead. If evidence is usually unavailable,
prioritize measuring when context distracts and consider a prefix-only
fallback. Select any settings on dev before reporting a test follow-up.

### Implemented follow-up

- **Stage 1, audit existing test predictions.** Lock the 30-paper sample and
  labels before revealing method names. Enter one gold unit per line as
  `1: description`, `2: description`, etc., or `NONE` when no unit is
  scorable. For each prediction, enter comma-separated unit IDs in exactly
  one of the three rating columns. Record support and evidence citations
  for additions in the notes column. Then run
  `python scripts/score_ms3_semantic_audit.py results/ms3-semantic-audit`.
  It validates complete labels, computes macro claim recall and contradiction
  rates on scorable examples, and reports paired paper-bootstrap recall
  differences. Availability strata and new-claim support are coded and
  summarized separately from the free-text notes.
- **Stage 2, dev fragment pilot.** Run
  `notebooks/archive/MS3_Semantic_Fragments_Colab.ipynb` on a Colab GPU.
  E5 ranks overlapping two-sentence windows from every eligible earlier
  paragraph against the unchanged prefix. Short paragraphs contribute one
  fragment. Use one fragment, at most 256 Qwen tokens, and the same
  generation and scoring settings. Store its paragraph and sentence offset.
  Compare with paragraph E5 to isolate fragment granularity, and with
  paragraph BM25 as the current system. Prefix-only dev predictions are
  already available under `results/ms3-utility/`.
- **Decision.** Score the same fixed dev sample for each system using the
  claim rubric before choosing whether to report a fragment follow-up.
  Inspect gains and failures by prior evidence availability. Compare
  contradiction counts alongside recall and review cases where they trade off.
  Report similarity metrics as secondary diagnostics. Keep the current
  test comparison unchanged until the audit identifies a reason for a new
  test run. No test generation is included in this notebook.

Save the export cell's output and import locally:

```sh
python scripts/import_ms3_colab.py notebooks/archive/MS3_Semantic_Fragments_Colab.ipynb --output results/ms3-fragments
```

### Fragment claim audit on dev

The saved fragment run makes it possible to evaluate the same four
methods on a new blinded dev worksheet: prefix only, paragraph BM25,
paragraph E5, and E5 fragments. Generate the packet with
`python scripts/prepare_ms3_semantic_audit.py --split dev --output results/ms3-fragment-semantic-audit`
and score completed labels with
`python scripts/score_ms3_semantic_audit.py results/ms3-fragment-semantic-audit`.
The local packet also has `04-evidence-after-unblinding.csv` with reconstructed
BM25 and E5 fragment excerpts. Read it only after locking claim labels.
Fragment token counts were checked against saved metadata. Paragraph E5
outputs are in the claim comparison, but we did not save their passage
IDs in that run, so do not assign evidence-level causes to them.

First-pass cases from a deterministic six-paper dev sample (two papers
per domain), reviewed with system names visible:

| Example | Gold detail | Fragment evidence and result |
|---|---|---|
| `2202.03704:0` | The horizon counts rounds played; the reference then introduces Auer's UCB1. | Fragment paragraph 1 names both UCB1 and Auer, but Qwen defines regret instead of introducing UCB1. This supports an evidence-use failure for the topic transition. The preserved round count is a separate unit. |
| `2510.25772:2` | The tokens train on one example while all DiT parameters stay frozen. | Fragment paragraph 4 supplies the one-example setup, but does not state which parameters stay frozen. The output preserves the sample and omits the freeze condition. No literal mention of “frozen” was found earlier; related wording could still supply the evidence. |
| `2409.19330:3` | The authors use accessible architecture and weights for inference, then convert data to match M3D. | Fragment paragraph 32 concerns how M3D processes images. The output mentions accessible architecture but moves into ablations and omits conversion. Earlier paragraph 31 mentions inference and is a candidate for a retrieval miss; it still needs evidence adjudication. |
| `2304.03589:1` | Sampling studies provide indirect evidence of redundancy in training data. | Fragment paragraph 10 describes selecting subsets to accelerate training. The output repeats the sampling topic without reporting the redundancy implication. The exact claim was not located in earlier text by literal search. |
| `2505.02862:2` | The reference describes what the framework figure highlights, then introduces its evaluation. | The fragment supplies the framework motivation. The output starts listing stages and misses the evaluation transition. |
| `2204.09715:3` | Pretraining used synchronous SGD for 30M steps, followed by FedAvg fine-tuning on Stack Overflow. | Fragment paragraph 2 provides broad background on language models. The output supplies a different training objective and omits the actual regimen. Earlier paragraph 13 mentions FedAvg, but a mention alone does not establish that the full training sequence was inferable. |

These cases separate incomplete evidence from evidence that was present but
unused. They do not show how often each occurs. For confirmatory counts,
score the 24 non-pilot papers before looking at the key. The older test
packet answers a separate question about the original MS3 systems and does
not have fragment outputs.


## Claim coverage and truncation audit

A follow-up AI audit checked 27 previously missing claims across BM25 top 3 on 17 development papers. One claim had complete support in the shortlist, and its paragraph already fit the 256-token cap. A fixed prefix-based BM25 sentence selector with neighboring sentences recovered zero missing claims. The video example had partial verification evidence at rank 3, while the stronger oracle sentence came from rank 4. These findings provide little support for another selector within this small BM25 shortlist. Dense top 3 remains unaudited. See [full annotations and procedure](results/ms3-shortlist-audit/README.md).

An expanded review screened all 475 eligible earlier paragraphs for those same 27 missing units. Complete support was found for 1 at top 3, 3 at top 5, 3 at top 10 and 3 across all earlier paragraphs. The two newly recoverable units first appeared at rank 4 and survived the 256-token head cap. No complete support was found for the other 24 units in the extracted earlier text. These single-reviewer AI judgments permit ambiguity and exclude figures and omitted equations. The depth counts measure evidence availability rather than generation gains. The expanded annotations are in results/ms3-shortlist-audit.
