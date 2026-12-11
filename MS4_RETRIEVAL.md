# MS4: retrieval extension, final results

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

Square brackets are 95% intervals from a paired bootstrap that resamples papers.
All rows use the same 150 test (or dev) IDs and the MS2 scorer, which reports stemmed ROUGE-L F1 and
DistilBERT BERTScore F1 (5 layers).

### Test results (150 examples, 30 papers)

| System | ROUGE-L F1 | BERTScore F1 | Source |
|---|---:|---:|---|
| Trigram LM (simple baseline) | 0.1079 | 0.7137 | `results/simple-test-metrics.json` |
| Frozen Qwen2.5-1.5B, prefix only (published baseline) | 0.2262 | 0.7865 | `results/strong-test-metrics.json` |
| Frozen + random earlier paragraph | 0.2264 | 0.7884 | `results/ms3-controls/` |
| Frozen + most recent paragraph | 0.2354 | 0.7905 | `results/ms3-hybrid/` |
| Frozen + E5 dense top-1 | 0.2454 | 0.7929 | `results/ms3/` |
| Frozen + BM25 top-1 (MS3) | 0.2483 | 0.7924 | `results/ms3/` |
| LoRA, prefix only | 0.2270 | 0.7884 | `results/ms4/test-ft-prefix-epoch-1-prefix-*` |
| **LoRA + BM25 top-1 (MS4)** | **0.2511** | **0.7961** | `results/ms4/test-ft-prefix-epoch-1-bm25-*` |

The LoRA adapter tested here was chosen **on dev, before any test run**, by the rule "highest dev ROUGE-L
among fine-tuned configurations" (`results/ms4/test-selection.json`). Test was run once.

## What we did after MS3

MS3 ended with BM25 top-1 helping a *frozen* model. Every MS3 variant changed only the passage given to the
model: dense retrieval, top-k, recency blends, sentence windows, learned rankers, draft queries, and 7B/8B
generators. MS4 asks the remaining question: **can the generator learn to use the retrieved passage better?**

1. **More training data from training papers only** (`ms4-augment.py`). Every eligible earlier
   paragraph of the 237 training papers becomes a new example. It is cut with the original dataset rules:
   paragraphs of at least 60 words, at least 3 preceding paragraphs, not the abstract, at least 15 prefix
   words, and a 10/30/60-word target. This gives 1,182 original + 5,599 new = **6,781 examples**.
   Dev and test papers are never read, and the training script refuses their IDs.
2. **Retrieval-aware LoRA fine-tuning** (`ms4-finetune.py`).
   - Model: LoRA with rank 16 and alpha 32 on all attention and MLP projections of Qwen2.5-1.5B Base.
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

### Why fine-tune Qwen with BM25 prompts

- **It was the remaining item of the proposal.** The plan was "BM25, then dense, then optional LoRA fine-tuning".
- **MS3 had ruled out the other levers.** Better passage selection and larger generators gave
  at most about +0.01. One untested explanation was that the base model never saw our format (passage +
  blank line + prefix → the author's next words), so it might use the passage poorly or write generic continuations.
- **The literature suggests it can help.** RA-DIT (Lin et al., ICLR 2024) reports gains from tuning the
  LM to use retrieved context, beyond changing the retriever. RAFT (Zhang et al., 2024) reports that
  mixing in examples whose context doesn't help makes the model robust to bad passages.
  This is why we include `ft-mix`.
- **The 2×2 design makes the outcome informative either way.** A gain would show the model can learn to use
  context. No gain would show that style and format are not the bottleneck.

### Dev results (150 examples, used for every choice)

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

Moving from epoch 1 to epoch 2 changes ROUGE-L by at most 0.003.

## Observations

- **Fine-tuning barely changed the model.** Training loss fell only from about 2.4 to 2.2–2.3 nats per
  target token. All fine-tuning effects on dev and test are under 0.005 ROUGE-L, and every interval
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

## Not in this document

Extension 2 (confidence) code is on this branch, in `ms4-confidence-*.py` and
`notebooks/MS4_Ext2_Confidence.ipynb`, but it has **not been run yet**.
`results/ms4-confidence/dev-annotation.csv` needs human `acceptable` labels.
