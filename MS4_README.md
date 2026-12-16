# MS4: methods, results and confidence

**MS3.** We kept Qwen2.5-1.5B frozen and added one earlier paragraph from the same paper, chosen by BM25,
before the prefix. This raised test ROUGE-L from 0.2262 to 0.2483, while a random paragraph gave no gain (0.2264).

**MS4.** We fine-tuned the same model with LoRA, and with BM25 it is our best system (0.2511), although the
fine-tuning step itself adds no significant gain. We then tested ways to tell when a suggestion can be
trusted. Agreement across 8 sampled outputs best predicts ROUGE-L (test AUROC 0.790, against 0.649 for token probability).

> **Update, December 13.** AI labels of whether a writer would accept each suggestion change the confidence result. Only 27% of test suggestions
> are acceptable, and 64% of those with ROUGE-L of at least 0.20 are not. Against these labels, sample agreement has AUROC 0.680, and
> suggestion length alone does as well (0.693). Self-evaluation, P(True) from [Kadavath et al. (2022)](https://arxiv.org/abs/2207.05221), adds to length most clearly
> (0.795 with a 7B evaluator), and an NLI evidence check doesn't help.
>
> We also tried to fix low-confidence suggestions. Retrieving 3 passages raised the acceptable rate from 28% to 33% on dev but changed nothing on test
> (25% for both, 28 cases). Context-aware decoding made it worse on dev (16%). Showing less helped more: a
> calibrated rule that shows the first 10 words or nothing helps 41% of test requests, against 17% for full length or nothing. It also shows more bad suggestions, and whether that trade is worth it depends on which judge made the labels. Predicting 10 words at a time, with a new search
> or with the author's real start, didn't make the next words better on test.
>
> **Best confidence result (December 15):** a linear probe on a 14B evaluator, trained on 3,582 AI-labeled suggestions from train papers, reaches test AUROC 0.870 and Brier 0.122,
> against 0.795 and 0.156 for length + P(True) 7B. With it, 72% of the suggestions we show are acceptable. The confidence results below use ROUGE-L as "good", so read them as predicting word
> overlap, not acceptability. A second AI judge agrees on 93% of test labels; no person has labeled them. See [PLANNING.md](PLANNING.md).
>
> **Metrics, showing confidence and the judges (December 16):** BLEURT and key-detail F1 do no better than ROUGE-L at tracking acceptability.
> A fact-checking metric, AlignScore, does best and catches invented numbers, but not reliably. A calibrated band with its track record and highlighted
> unsupported numbers and names hold up on test. A third judge from another company (GPT-5.5) agrees well, and every main result holds on its labels.
> See [MS4_METRICS_AND_DISPLAY.md](MS4_METRICS_AND_DISPLAY.md).

Contents: [Method](#method) · [Results](#results) · [Confidence](#confidence) ·
[Observations](#observations) · [Reproduce](#reproduce) · [References](#references)

## Key points

1. **Best system: BM25 top-1 + LoRA-tuned Qwen2.5-1.5B. On test it scores 0.2511 ROUGE-L and 0.7961 BERTScore**,
   compared with 0.2262 / 0.7865 for the published baseline (frozen prefix-only Qwen).
   Both gains are significant: **+0.025 [+0.010, +0.041]** ROUGE-L and **+0.010 [+0.003, +0.017]** BERTScore.
2. **The improvement comes from retrieval, not fine-tuning.** LoRA fine-tuning alone changed test ROUGE-L by
   +0.001 [−0.010, +0.012] without retrieval and +0.003 [−0.005, +0.011] with BM25. Neither change is
   significant. Adding BM25 to the *same* fine-tuned model gives **+0.024 [+0.010, +0.041]**.
3. **Relevance is what helps, not extra text.** A random earlier paragraph scores 0.2264, the same as
   no context (0.2262). The most recent paragraph scores 0.2354. The BM25-selected paragraph scores 0.2483.
4. **After fine-tuning, BM25's BERTScore gain is clearly positive: +0.008 [+0.002, +0.014].** In MS3, on the
   frozen model, that test interval included zero.
5. **Changing decoding hurts.** On dev, repetition penalties and no-repeat-3-gram decoding lowered
   ROUGE-L by 0.02 to 0.09. All of these losses are significant. Scientific prose legitimately repeats its
   own terms.
6. **Sampling consistency is the best predictor of ROUGE-L, but not yet of acceptability** (see the update above). Test AUROC is 0.790 against 0.649 for mean token
   probability (difference +0.141 [+0.050, +0.229]). The 30% most consistent suggestions score 0.374
   ROUGE-L, against 0.251 for all suggestions.
7. **Replacing low-confidence suggestions didn't help on test.** Handing them to a 7B model changed
   ROUGE-L by +0.0001 [−0.004, +0.004].

Square brackets are 95% intervals from a paired bootstrap that resamples papers.
All rows use the same 150 test (or dev) IDs and the MS2 scorer, which reports stemmed ROUGE-L F1 and
DistilBERT BERTScore F1 (5 layers).

## Method

### Task, data and evaluation

Given the start of a paragraph and the earlier paragraphs of the same paper, the system predicts the author's
next 10, 30 or 60 words. The splits share no papers: 1,182 train, 150 dev and 150 test examples from
237, 30 and 30 arXiv papers. We report stemmed ROUGE-L F1 and BERTScore F1 [12]. Settings are chosen on dev.
Generation is greedy, with up to 2,048 input tokens, and stops at the target word count.

### Retrieval

The query is the paragraph prefix, and the candidates are earlier paragraphs of the same paper. BM25
(k1=1.2, b=0.75) picks one passage of at most 256 tokens, which goes before the prefix. This follows
In-Context RALM [1], which prepends retrieved text to an unchanged language model. Dense retrieval uses E5-small-v2 [13].

### Fine-tuning

MS3 ended with BM25 top-1 helping a *frozen* model. Every MS3 variant changed only the passage given to the
model: dense retrieval, top-k, recency blends, sentence windows, learned rankers, draft queries, and 7B/8B
generators. MS4 asks the remaining question: **can the generator learn to use the retrieved passage better?**

1. **More training data from training papers only** (`ms4-augment.py`). Every eligible earlier
   paragraph of the 237 training papers becomes a new example. It is cut with the original dataset rules:
   paragraphs of at least 60 words, at least 3 preceding paragraphs, not the abstract, at least 15 prefix
   words, and a 10/30/60-word target. This gives 1,182 original + 5,599 new = **6,781 examples**.
   Dev and test papers are never read, and the training script refuses their IDs.
2. **Retrieval-aware LoRA fine-tuning** (`ms4-finetune.py`).
   - Model: LoRA [4] with rank 16 and alpha 32 on all attention and MLP projections of Qwen2.5-1.5B Base.
   - Prompt: identical to inference, with the BM25 passage, a blank line, then the prefix. Loss is on target tokens only.
   - Optimizer: AdamW at 2e-4 with a cosine schedule, about 8k tokens per step, and 2 epochs.
   - Hardware: bf16 on an L4, about 11–14 minutes per adapter.
3. **A 2×2 design that separates the two effects.** It crosses {frozen, fine-tuned} with {prefix only,
   + BM25}, using three adapters that differ only in their training prompts:
   - `ft-prefix`: trained without passages;
   - `ft-bm25`: trained with BM25 passages;
   - `ft-mix`: 30% prefix-only and 70% BM25 (RAFT-style robustness to unhelpful context).

   We evaluated each adapter after epoch 1 and epoch 2, with and without retrieval.
4. **Decoding sweep** on frozen BM25: repetition penalty 1.1 and 1.2, and no-repeat-3-gram.
5. **One test run** of the selected adapter, in both conditions.

#### Why fine-tune Qwen with BM25 prompts

- **It was the remaining item of the proposal.** The plan was "BM25, then dense, then optional LoRA fine-tuning".
- **MS3 had ruled out the other levers.** Better passage selection and larger generators gave
  at most about +0.01. One untested explanation was that the base model never saw our format (passage +
  blank line + prefix → the author's next words), so it might use the passage poorly or write generic continuations.
- **The literature suggests it can help.** RA-DIT [2] reports gains from tuning the
  LM to use retrieved context, beyond changing the retriever. RAFT [3] reports that
  mixing in examples whose context doesn't help makes the model robust to bad passages.
  This is why we include `ft-mix`.
- **The 2×2 design makes the outcome informative either way.** A gain would show the model can learn to use
  context. No gain would show that style and format are not the bottleneck.

## Results

### Test: generation quality (150 examples, 30 papers)

| System | ROUGE-L F1 | BERTScore F1 | Source |
|---|---:|---:|---|
| Trigram LM (simple baseline) | 0.1079 | 0.7137 | `results/simple-test-metrics.json` on the `ms2` branch |
| Frozen Qwen2.5-1.5B, prefix only (published baseline) | 0.2262 | 0.7865 | `results/strong-test-metrics.json` |
| Frozen + random earlier paragraph | 0.2264 | 0.7884 | `results/ms3-controls/` |
| Frozen + most recent paragraph | 0.2354 | 0.7905 | `results/ms3-hybrid/` |
| Frozen + E5 dense top-1 | 0.2454 | 0.7929 | `results/ms3/` |
| Frozen + BM25 top-1 (MS3) | 0.2483 | 0.7924 | `results/ms3/` |
| LoRA, prefix only | 0.2270 | 0.7884 | `results/ms4/test-ft-prefix-epoch-1-prefix-*` |
| **LoRA + BM25 top-1 (MS4)** | **0.2511** | **0.7961** | `results/ms4/test-ft-prefix-epoch-1-bm25-*` |

The LoRA adapter tested here was chosen **on dev, before any test run**, by the rule "highest dev ROUGE-L
among fine-tuned configurations" (`results/ms4/test-selection.json`). For this extension, test was run once.

### Dev: generation quality (150 examples, used for every choice)

| Generator | Prefix only | + BM25 | BM25 gain [95% CI] |
|---|---:|---:|---|
| Frozen | 0.1826 / 0.7704 | 0.2168 / 0.7851 | +0.034 |
| `ft-prefix` | 0.1851 / 0.7751 | 0.2160 / 0.7852 | +0.031 [+0.014, +0.050] |
| `ft-mix` | 0.1880 / 0.7747 | 0.2181 / 0.7876 | +0.030 [+0.011, +0.050] |
| `ft-bm25` | 0.1866 / 0.7751 | 0.2129 / 0.7857 | +0.026 [+0.012, +0.042] |

Cells show ROUGE-L / BERTScore, and the CI is for ROUGE-L.

| Variant (dev, BM25 prompts) | ROUGE-L | Δ vs frozen BM25 [95% CI] |
|---|---:|---|
| `ft-prefix`, epoch 1 (**selected**) | 0.2204 | +0.004 [−0.005, +0.012] |
| `ft-mix`, epoch 1 / epoch 2 | 0.2179 / 0.2181 | +0.001 / +0.001 |
| `ft-bm25`, epoch 1 / epoch 2 | 0.2131 / 0.2129 | −0.004 / −0.004 |
| Frozen, no-repeat-3-gram | 0.1947 | −0.022 [−0.033, −0.012] |
| Frozen, repetition penalty 1.1 | 0.1849 | −0.032 [−0.042, −0.021] |
| Frozen, repetition penalty 1.2 | 0.1299 | −0.087 [−0.101, −0.074] |

Moving from epoch 1 to epoch 2 changes ROUGE-L by less than 0.005.

## Confidence

### Confidence method

A confidence score should be high when the suggestion is good. We call a suggestion **good** when its ROUGE-L is
at least 0.20, the median on the training examples. AUROC is the chance that a good suggestion
gets a higher score than a bad one, so 0.5 is chance. Each comparison uses the same 150 examples per split.

**Signals on the frozen BM25 system**
- *Token probability*: mean probability of the generated tokens (the baseline), plus minimum and mean log-probability and entropy.
- *P(True)* [5]: the same model is asked, with few-shot examples, whether the suggestion is right.
- *NLI*: DeBERTa-v3 entailment and contradiction between the suggestion and the passage or prefix.
- *Learned predictor*: logistic regression on the signals above and surface features, trained on
  suggestions for the 1,182 training examples.
- *Hidden-state probe*: logistic regression on the generator's hidden states, related to [8] and [9]. The
  layer and regularization were chosen by cross-validation on training papers.

**Signals on the final LoRA + BM25 system**
- *Token probability*: as above.
- *Consistency*: draw 8 samples (temperature 0.7, top-p 0.95) and average the ROUGE-L between the greedy
  suggestion and each sample. This is the sampling-based score of CoCoA's Eq. 8 [6] with ROUGE-L as the
  similarity. SelfCheckGPT [7] and semantic entropy [10] also rely on agreement between samples.

**Acting on low confidence.** We tried two replacements on the final system:
- *7B handoff*: when mean token probability is below a threshold, use Qwen2.5-7B + BM25 instead, as in an LLM cascade [11].
  The threshold (0.378, the 20th percentile on dev) was fixed before the 7B test run.
- *Consensus (MBR)*: among the greedy output and the 8 samples, keep the one that agrees most with the others.

### Confidence results

**Final system (LoRA + BM25)**

| Signal | Dev AUROC | Test AUROC | Test difference from token probability | Test ROUGE-L, top 30% |
|---|---:|---:|---|---:|
| Mean token probability | 0.627 | 0.649 | | 0.334 |
| Mean probability of the 8 samples | 0.671 | 0.682 | +0.033 [−0.033, +0.109] | 0.340 |
| **Consistency** | **0.776** | **0.790** | **+0.141 [+0.050, +0.229]** | **0.374** |
| Consistency + token probability (rank sum) | 0.735 | 0.763 | +0.114 [+0.066, +0.168] | 0.349 |

All 150 test suggestions average 0.251 ROUGE-L. On dev, consistency also beats token probability: +0.149 [+0.060, +0.229].

Target length doesn't explain this result:
- Length alone gives AUROC 0.517 on dev and 0.553 on test. Within each length, consistency scores 0.73 to 0.85
  and beats token probability on both splits.
- Short targets are over-represented in the top 30%: 30 of the 45 test suggestions have 10 words. Choosing the top 30%
  *within* each length gives 0.376, a gain of [+0.080, +0.166] over all suggestions.

**Frozen BM25 system**

| Signal | Dev AUROC | Test AUROC |
|---|---:|---:|
| Mean token probability | 0.549 | 0.634 |
| Minimum token log-probability | 0.624 | 0.604 |
| Mean token entropy | 0.545 | 0.645 |
| P(True) | 0.474 | 0.623 |
| NLI entailment (max) | 0.557 | 0.562 |
| NLI contradiction (max) | 0.537 | 0.536 |
| Learned predictor | 0.571 | 0.716 |
| Hidden-state probe | 0.658 | 0.693 |

The learned predictor doesn't significantly beat mean token probability on either split. The probe does on
dev ([+0.019, +0.219]) but not on test ([−0.030, +0.154]). Consistency was not run on this system,
so these rows are not a direct comparison with it.

**Replacing low-confidence suggestions (final system, ROUGE-L change)**

| Action | Dev | Test |
|---|---|---|
| **7B handoff, threshold fixed on dev** | +0.0071 [+0.0004, +0.0149] | **+0.0001 [−0.0035, +0.0038]** |
| 7B handoff, triggered by consistency | +0.0036 [−0.0009, +0.0087] | +0.0008 [−0.0071, +0.0072] |
| MBR, low token probability only | −0.0008 [−0.0050, +0.0030] | +0.0010 [−0.0036, +0.0061] |
| MBR, low consistency only | +0.0032 [−0.0008, +0.0074] | −0.0039 [−0.0134, +0.0029] |
| MBR on everything | −0.0022 [−0.0095, +0.0055] | +0.0052 [−0.0081, +0.0172] |
| 7B on everything (reference) | +0.0057 [−0.0098, +0.0210] | +0.0023 [−0.0175, +0.0198] |

### What the confidence results mean

1. **Agreement says more than probability here.** CoCoA [6] reports that *combining* the two works best in question
   answering, summarization and translation. Our simple rank sum scored lower than consistency alone. We didn't
   implement CoCoA's own way of combining them, so this doesn't contradict that paper.
2. **The practical use is choosing which suggestions to show.** Showing only the most consistent 30% raises average quality.
   It doesn't improve the suggestions themselves, and it needs 8 extra samples per suggestion.
3. **The handoff failed for two visible reasons.** The dev threshold selected only 13 of 150 test examples (9%), not 20%.
   The 7B is also barely better than our system overall (+0.002). The dev gain was weak evidence from the start:
   we chose 20% and the 7B after trying several cutoffs and two larger models, and its interval doesn't
   account for that search.
4. **P(True) was unreliable.** It is at chance on dev. Kadavath et al. [5] find that self-evaluation improves with
   model size, and ours has only 1.5B parameters.

### Limits

- "Good" is defined by ROUGE-L, and consistency is also computed with ROUGE-L. Only human labels could show that
  consistency predicts what a reader would accept, and we have none. AI labels suggest it does so only weakly. The sheets are in [results/ms4-labels](results/ms4-labels/README.md).
- With 30 papers per split, intervals are wide. We compared several signals and didn't correct for multiple comparisons.
- The top-30% advantage of consistency over token probability is +0.040 [−0.008, +0.069] on test. AUROC is the
  stronger evidence that consistency is better.

## Observations

- **Fine-tuning barely changed the model.** Training loss fell only from about 2.4 to 2.2–2.3 nats per
  target token. All fine-tuning effects on dev and test are under 0.006 ROUGE-L, and every interval
  includes zero. Training *with* passages (`ft-bm25`) was not better than training without them.
- **Retrieval's gain is stable across all generators.** It is about +0.024 to +0.034 ROUGE-L on the frozen
  model, on every adapter, and on both splits.
- `ft-mix` hits the requested length slightly more often than the frozen model (99.3% vs 98.7% exact on dev). It
  shifts some quality between target lengths: on dev, 30-word ROUGE-L goes from 0.229 to 0.235 and
  60-word from 0.205 to 0.217, while 10-word goes from 0.217 to 0.208. The total is unchanged.

## Why BM25 improves and fine-tuning doesn't

1. **BM25 supplies paper-specific information.** The random-paragraph control matches no context
   (0.2264 vs 0.2262), so extra text alone does nothing. Recency helps a little (0.2354), and lexical
   relevance helps most (0.2483). The selected paragraph shares the terms the author is about to use:
   method names, datasets, acronyms, numbers. ROUGE-L rewards reproducing them, and BERTScore now
   shows the gain as well.
2. **Fine-tuning can only change *how* the model writes, and that was already fine.** Qwen's pretraining
   includes large amounts of scientific text, so the base model already writes in this register. The small
   loss drop and the null effect show little style mismatch was left to fix. This agrees with MS3, where
   moving to 7B or 8B models gave tiny gains: generator capability is not the bottleneck.
3. **The remaining errors are mostly missing information.** In the MS3 claim audit, only 3 of 27 missed
   claims were fully supported by any earlier extracted paragraph. Some evidence sits in tables or
   figures, and much of it appears for the first time in the target sentence. No generator can recover what
   isn't in its input. This is why the gain from relevance saturates at about +0.025 ROUGE-L.

## Reproduce

- Colab: `notebooks/MS4_Ext1_LoRA_Finetune.ipynb` (built by `scripts/build_ms4_notebook.py`). Use an L4 or
  A100. It mounts Google Drive and resumes from 20-step checkpoints. After each adapter it prints a
  results archive. Import the archive with:
  `python scripts/import_ms3_colab.py notebooks/MS4_Ext1_LoRA_Finetune.ipynb --output results/ms4`
- Command line:
  ```sh
  python ms4-augment.py --train data/processed/train.jsonl --output data/ms4/train-augmented.jsonl --include-original
  python ms3-retrieve.py --inputs data/ms4/train-augmented.jsonl --output runs/ms4/train-bm25-inputs.jsonl --method bm25 --top-k 1 --context-tokens 256
  python ms4-finetune.py --prompts runs/ms4/train-bm25-inputs.jsonl --gold data/ms4/train-augmented.jsonl \
      --output runs/ms4/ft-prefix --model .models/qwen --epochs 2 --prefix-only-fraction 1.0 --save-every-epoch
  python strong-baseline.py --inputs runs/ms4/test-bm25-inputs.jsonl --output results/ms4/test-ft-prefix-epoch-1-bm25-predictions.jsonl \
      --model .models/qwen --adapter runs/ms4/ft-prefix/epoch-1 --device cuda
  python score.py --gold data/processed/test.jsonl --predictions results/ms4/test-ft-prefix-epoch-1-bm25-predictions.jsonl \
      --bert-model .models/bertscore --bert-layers 5 --device cuda --output results/ms4/test-ft-prefix-epoch-1-bm25-metrics.json
  ```
- `strong-baseline.py` gained `--adapter`, `--repetition-penalty`, and `--no-repeat-ngram-size`. The defaults leave
  MS2 and MS3 generation unchanged.
- Software for the reported runs: torch 2.14.1+cu130, transformers 4.57.3, peft 0.17.1.
  Adapters are not committed; each is about 70 MB, and they can be rebuilt in about 12 minutes on an L4.

### Confidence

- `notebooks/MS4_Ext2_Confidence.ipynb`: signals on the frozen system. Results: `results/ms4-confidence/`.
- `notebooks/MS4_Ext2b_LowConfidence.ipynb`: 7B handoff, sampling, MBR and the probe. Results: `results/ms4-lowconf/`.
  It needs the `ft-prefix/epoch-1` adapter on Google Drive. `scripts/build_ms4_lowconf_notebook.py` rebuilds it without outputs.
- `python scripts/check_ms4_consistency.py`: top-30% checks with target length held fixed (CPU).
- `python scripts/build_ms4_label_sheets.py`: the AI and human label sheets.
- `python scripts/explore_ms4_low_confidence.py`: first-pass calibration and low-confidence analysis (CPU). See [PLANNING.md](PLANNING.md).
- Both notebooks print an archive. Import it with `scripts/import_ms3_colab.py`, as above.

## References

Each entry was checked against its arXiv, ACL Anthology or NeurIPS record.

1. Ram et al. (2023). [In-Context Retrieval-Augmented Language Models](https://aclanthology.org/2023.tacl-1.75/). TACL.
2. Lin et al. (2024). [RA-DIT: Retrieval-Augmented Dual Instruction Tuning](https://arxiv.org/abs/2310.01352). ICLR.
3. Zhang et al. (2024). [RAFT: Adapting Language Model to Domain Specific RAG](https://arxiv.org/abs/2403.10131). arXiv:2403.10131.
4. Hu et al. (2021). [LoRA: Low-Rank Adaptation of Large Language Models](https://arxiv.org/abs/2106.09685). arXiv:2106.09685.
5. Kadavath et al. (2022). [Language Models (Mostly) Know What They Know](https://arxiv.org/abs/2207.05221). arXiv:2207.05221.
6. Vashurin et al. (2025). [CoCoA: A Minimum Bayes Risk Framework Bridging Confidence and Consistency for Uncertainty Quantification in LLMs](https://papers.nips.cc/paper_files/paper/2025/file/98d2006bf15f00e2ff293dfba4acb8b2-Paper-Conference.pdf). NeurIPS.
7. Manakul et al. (2023). [SelfCheckGPT: Zero-Resource Black-Box Hallucination Detection for Generative Large Language Models](https://aclanthology.org/2023.emnlp-main.557/). EMNLP.
8. Kossen et al. (2024). [Semantic Entropy Probes: Robust and Cheap Hallucination Detection in LLMs](https://arxiv.org/abs/2406.15927). arXiv:2406.15927.
9. Obeso et al. (2025). [Real-Time Detection of Hallucinated Entities in Long-Form Generation](https://arxiv.org/abs/2509.03531). arXiv:2509.03531.
10. Kuhn et al. (2023). [Semantic Uncertainty: Linguistic Invariances for Uncertainty Estimation in Natural Language Generation](https://arxiv.org/abs/2302.09664). ICLR.
11. Chen et al. (2023). [FrugalGPT: How to Use Large Language Models While Reducing Cost and Improving Performance](https://arxiv.org/abs/2305.05176). arXiv:2305.05176.
12. Zhang et al. (2020). [BERTScore: Evaluating Text Generation with BERT](https://arxiv.org/abs/1904.09675). ICLR.
13. Wang et al. (2022). [Text Embeddings by Weakly-Supervised Contrastive Pre-training](https://arxiv.org/abs/2212.03533). arXiv:2212.03533.
