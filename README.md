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

Retrieval extension final results (LoRA fine-tuning + BM25, 2x2 ablation, test results): [MS4_RETRIEVAL.md](MS4_RETRIEVAL.md).
