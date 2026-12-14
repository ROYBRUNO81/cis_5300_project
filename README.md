# ContextComplete

CIS 5300 Term Project, Fall 2026

Bruno Ndiba Mbwaye Roy, Sheila Nalubega, Hansheng Zhu

We evaluate how well a frozen language model completes scientific paragraphs.
The input is a paragraph prefix, and the reference is the author's next 10,
30, or 60 words. MS3 adds earlier paragraphs from the same paper to the
generator input and compares BM25 and dense selection with random and recent
passages.

- [Shared experiment settings](ms3-config.json)
- [Retrieval and evaluation instructions](MS3_RETRIEVAL.md)
- [Colab notebook for the top-k comparison](notebooks/archive/MS3_TopK_Colab.ipynb)
- [Dataset description](report/milestone1_data_description.md)

The prefix-only Qwen baseline and shared data, generator, and scorer remain
here for matched comparisons. Baseline ROUGE-L F1 and BERTScore F1 were
0.2262 and 0.7865. The simple trigram baseline scored 0.1079 and 0.7137.
The full MS2 report, simple baseline implementation, and packaging tools
are on the [ms2 branch](https://github.com/ROYBRUNO81/cis_5300_project/tree/ms2).

## Milestone 4

- **MS3:** adding one relevant earlier paragraph (BM25) to a frozen Qwen2.5-1.5B raised test ROUGE-L from 0.2262 to 0.2483.
- **MS4:** LoRA + BM25 is our best system (0.2511), with no significant gain from fine-tuning itself. Agreement across
  8 sampled outputs best predicts ROUGE-L (test AUROC 0.790), but it predicts whether a suggestion is acceptable much less well (0.680).

Methods, results, confidence and references: [MS4_README.md](MS4_README.md).
What we are working on now: [PLANNING.md](PLANNING.md).
Label instructions: [results/ms4-labels](results/ms4-labels/README.md).
