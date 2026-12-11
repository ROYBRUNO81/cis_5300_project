# Archived notebooks (MS2 and MS3 — not MS4 work)

These notebooks produced the **Milestone 2 and Milestone 3** results. They are kept so every number the
final report cites can be reproduced. **None of them is part of the MS4 extension work.** MS4 lives in
`notebooks/MS4_Ext1_LoRA_Finetune.ipynb` and `notebooks/MS4_Ext2_Confidence.ipynb` (see `MS4_RETRIEVAL.md`).

| Notebook | Milestone | What it produced | Results folder |
|---|---|---|---|
| `MS2_Colab.ipynb` | MS2 | Trigram and frozen Qwen2.5-1.5B prefix-only baselines | `results/simple-*`, `results/strong-*` |
| `MS3_TopK_Colab.ipynb` | MS3 | BM25 / dense top-k retrieval sweep (executed copy with outputs) | `results/ms3-topk/` |
| `MS3_Controls_Colab.ipynb` | MS3 | Random and most-recent paragraph controls | `results/ms3-controls/` |
| `MS3_Utility_Colab.ipynb` | MS3 | Likelihood-labeled passage ranker (utility) | `results/ms3-utility/` |
| `MS3_Cross_Encoder_Colab.ipynb` | MS3 | MiniLM cross-encoder ranker | `results/ms3-cross-encoder/` |
| `MS3_Draft_Guided_Colab.ipynb` | MS3 | Draft-guided BM25 query | `results/ms3-draft/` |
| `MS3_Generator_7B_Colab.ipynb` | MS3 | Qwen2.5-7B (4-bit) generator follow-up | `results/ms3-generator-7b/` |
| `MS3_Qwen3_8B_Colab.ipynb` | MS3 | Qwen3-8B-Base (NF4) vs 1.5B, retrieval-gain comparison, blinded claim review sheet | `results/ms3-qwen3-8b/` |
| `MS3_Semantic_Fragments_Colab.ipynb` | MS3 | Fragment retrieval and semantic claim audit | `results/ms3-fragments/`, `results/ms3-fragment-semantic-audit/` |
| `MS3_Claim_Evidence_Colab.ipynb`, `MS3_Table_Evidence_Colab.ipynb`, `MS3_Matched_Table_Colab.ipynb` | MS3 | Claim-evidence and table-evidence audits | `results/ms3-tables/`, `results/ms3-matched-tables/` |

`results/ms3-semantic-audit/` holds the MS3 claim-unit audit (reference units, blinded ratings, unblinding key).

The unblinding keys (`results/ms3-qwen3-8b/review-key.csv`, `results/ms3-semantic-audit/03-unblinding-key.csv`)
are deliberately **not committed** until the blinded claim ratings are finished, so raters cannot see which
system wrote each continuation.
