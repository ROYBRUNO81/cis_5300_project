# MS4 planning

Last updated: Sunday, December 13, 2026. MS4 is due **Thursday, December 17**.
Update the status table when something changes. Methods and finished results are in [MS4_README.md](MS4_README.md).

## Where we are

| Work | Status | Owner |
|---|---|---|
| Retrieval: BM25, controls, LoRA | Done | Hansheng, Sheila |
| Confidence signals compared, using ROUGE-L as "good" | Done | Hansheng |
| AI labels for all 300 dev and test suggestions | Done | Hansheng (Claude as judge) |
| Calibration on those labels | First pass done. **No signal clearly beats suggestion length yet** | Hansheng |
| Cause 1: is the metric wrong? | **Yes.** ROUGE-L often rewards unacceptable suggestions | Hansheng |
| Cause 2: is context missing? | **Often.** Next: generate with more context | Hansheng |
| Cause 3: does the model ignore good context? | First evidence says sometimes. Next: attention test | Hansheng |
| Human check of the AI labels, 30 each | To do, about 45 minutes each | Sheila, Bruno |
| Report, slides, zip | To do | Hansheng drafts; Sheila and Bruno review |
| Video | To do | Everyone |

## Main question

When can a writer trust a suggestion, and what can we do when they can't?

## Objective A: a confidence score that means what it says

**Goal.** When the system says 0.8, about 80% of those suggestions should be acceptable to a writer. This is calibration.

**Why calibrate?**
- Our proposal promised a score between 0 and 1 that estimates the probability that a suggestion is acceptable.
- Ranking good above bad is not enough. A writer needs a score they can act on: show the suggestion, or stay silent.
- An uncalibrated cutoff already failed. A token-probability cutoff meant to catch the lowest 20% on dev caught only 9% on test.

**Labels.** Claude (`claude-opus-5-5`) labeled every suggestion with [our rubric](results/ms4-labels/README.md). Each batch was a fresh
call that saw only the text, never a confidence score or ROUGE-L. Relabeling 30 suggestions gave the same answer for 29.
That shows the judge is consistent, not that it is right, so Sheila and Bruno each label the same 30. If AI–human agreement is under about
80%, or clearly below human–human agreement, we call these results exploratory. LLM judges have known biases [5].

**What we found.** Only 33% of dev and **27% of test suggestions are acceptable**. Maps are fit on dev and tested on test:

| Information used | Test AUROC | Test Brier (lower is better) |
|---|---:|---:|
| Always predict the dev average | 0.500 | 0.201 |
| Token probability | 0.480 | 0.206 |
| Sample agreement | 0.680 | 0.194 |
| Suggestion length (10, 30 or 60 words) | 0.693 | **0.172** |
| **Length + sample agreement** | **0.748** | 0.175 |

- Sample agreement still beats token probability on AUROC: difference [+0.08, +0.32].
- But it is far weaker than with ROUGE-L as "good" (0.790). Much of what it captures is length: 49% of 10-word suggestions are
  acceptable, against 17% of 30-word and 6% of 60-word ones.
- Adding agreement to length raises AUROC by 0.054, [−0.001, +0.114]. This is promising, not established.

**Next.** Two signals we haven't tried:
1. *Unsupported numbers:* does the suggestion contain a number or citation that isn't in the prefix or passage?
2. *Agreement across passages:* generate with different passages and compare the outputs. REPLUG [1] motivates this, as our literature
   review suggested. The context runs below produce these outputs anyway.

## Objective B: explain low confidence, then fix it

Low and high confidence are the bottom and top 30% by sample agreement *within* each length (43 suggestions each per split).
Brackets are 95% intervals that resample papers.

### Cause 1: is the metric wrong? Yes, but not how we expected

- **Expected:** good suggestions with different wording get a low ROUGE-L.
- **Tried:** compared ROUGE-L with the AI labels.
- **Observed:** that happens, but the opposite is far more common.

| | Dev | Test |
|---|---:|---:|
| ROUGE-L at least 0.20, but **not** acceptable | 45 of 79 (57%) | 55 of 86 (**64%**) |
| ROUGE-L under 0.20, but acceptable | 15 of 71 (21%) | 10 of 64 (16%) |

  *Example (test, ROUGE-L 0.70).* The prefix thanks a funder. Our system writes "of National Natural Science Foundation of China (Grant No.
  62073202)". The real number is 62176153. The wording matches, and the fact is invented.
- **So next:** judge confidence by acceptability, and report ROUGE-L only as word overlap.

### Cause 2: is context missing? Often

- **Expected:** low confidence means the passage lacks what the model needs.
- **Tried:** Claude labeled whether each passage and prefix contain what the author wrote next, following the idea of sufficient context [4].
  The judge didn't see our suggestion.
- **Observed:**

| Test | Low confidence | High confidence | High − low |
|---|---:|---:|---|
| Passage and prefix have **none** of the needed content | 58% | 37% | [−39, −2] points |
| They have **all** of it | 7% | 23% | [+3, +31] points |

  Dev agrees (none: 67% vs 33%). Better context also goes with better suggestions: on test, 20% are acceptable with no needed content, 32% with
  some and 43% with all (dev: 20%, 35%, 64%).
- **So next:** for low-confidence dev cases, generate with the top 3 passages in a larger budget, the neighbors of the top passage, a
  random passage, and the best passage chosen using the answer. The last one is an upper bound, not a usable system.
- **Fix if it works:** retrieve more only when confidence is low. If even the best passage doesn't help, stay silent.
- **Caution:** much of this content may not be in the paper yet. In MS3, earlier paragraphs fully supported only 3 of 27 missed claims.

### Cause 3: does the model ignore good context? Sometimes

- **Expected:** with the needed content in front of it, the model should succeed.
- **Tried:** looked only at suggestions whose passage and prefix contain everything needed.
- **Observed:** 12 of 21 on test and 9 of 25 on dev were still unacceptable. Joren et al. [4] also find that smaller models often fail with
  sufficient context.
- **So next:** measure attention on the passage, as in Lookback Lens [6]. Attention alone doesn't prove use, so also remove or swap
  the passage and measure how much the output probability changes.
- **Fix if it works:** context-aware decoding [7], which gives the passage more weight.

### What errors look like

On test, the main problem among the 109 unacceptable suggestions is a wrong claim (55), invented details (29), repetition (15), generic text
(6) or a misplaced copy of the passage (4).

### How we decide

Choose a fix on dev, then run test once for it. We have already looked at the test results above, so they are exploratory. The earlier
attempts stay in the report: the 7B handoff and consensus choice gave no significant ROUGE-L gain on test.

## Literature we build on

| Review section | Paper | How we use it |
|---|---|---|
| 1. Retrieval | REPLUG, Shi et al. (2024) [1] | Frozen model plus retrieved text; relevance matters; disagreement across passages as a confidence signal |
| 2. Text completion | ScholarCopilot, Wang et al. (2025) [2] | Same setting, academic writing. It doesn't test whether confidence predicts acceptability; we do |
| 3. Confidence and calibration | **To add: the paper from section 3 of our review** | Our main comparison for Objective A |

Until we add the section 3 paper, the closest match we found is Huang et al. (2024) [3]. They also use sample agreement as confidence, check an AI judge
against people (75 samples per task), and find that relevant documents improve calibration on two of three measures.

## Schedule

Sheila is unavailable Monday and Bruno is unavailable Tuesday, so their work is light and Hansheng takes the rest.

| Day | Hansheng | Sheila | Bruno |
|---|---|---|---|
| Mon, Dec 14 | More-context and attention runs; the two new signals | Nothing | Nothing |
| Tue, Dec 15 | Analyze results; draft the report, including error analysis | Label 30 (about 45 min) | Nothing |
| Wed, Dec 16 | Finish the report; draft slides; build the zip | Review the error analysis; choose 2–3 examples | Label 30 (about 45 min); polish the slides |
| Wed evening | Record the video together | Record | Record |
| Thu, Dec 17 | Submit | Final read | Final read |

**If time runs short:** context, then the two new signals, then attention. Attention can be future work.

## How to write up each exploration

What we expected, what we tried, what we observed (number, interval, one real example), and what we did next.

## Reproduce

- `python scripts/label_with_claude.py acceptable dev`: AI labels. Use `sufficiency` for passages, and `test` or `repeat` for the other sets.
- `python scripts/analyze_ms4_labels.py`: every number in Objectives A and B. Rerun it after the human sheets are filled in to get agreement.
- `python scripts/explore_ms4_low_confidence.py`: the earlier version, using ROUGE-L as "good".

## References

1. Shi et al. (2024). [REPLUG: Retrieval-Augmented Black-Box Language Models](https://aclanthology.org/2024.naacl-long.463/). NAACL.
2. Wang et al. (2025). [ScholarCopilot: Training Large Language Models for Academic Writing with Accurate Citations](https://arxiv.org/abs/2504.00824). arXiv:2504.00824.
3. Huang et al. (2024). [Calibrating Long-form Generations from Large Language Models](https://aclanthology.org/2024.findings-emnlp.785/). Findings of EMNLP.
4. Joren et al. (2024). [Sufficient Context: A New Lens on Retrieval Augmented Generation Systems](https://arxiv.org/abs/2411.06037). arXiv:2411.06037.
5. Zheng et al. (2023). [Judging LLM-as-a-Judge with MT-Bench and Chatbot Arena](https://arxiv.org/abs/2306.05685). NeurIPS Datasets and Benchmarks.
6. Chuang et al. (2024). [Lookback Lens](https://arxiv.org/abs/2407.07071). EMNLP.
7. Shi et al. (2023). [Trusting Your Evidence: Hallucinate Less with Context-aware Decoding](https://arxiv.org/abs/2305.14739). arXiv:2305.14739.
