# MS4 planning

Last updated: Sunday, December 13, 2026. MS4 is due **Thursday, December 17**.
Update the status table when something changes. Methods and finished results are in [MS4_README.md](MS4_README.md).

## Where we are

| Work | Status | Owner |
|---|---|---|
| Retrieval: BM25, controls, LoRA | Done | Hansheng, Sheila |
| Confidence signals compared | Done. Sampling consistency is best (test AUROC 0.790, against 0.649 for token probability) | Hansheng |
| First calibration, using ROUGE-L as "good" | Done, first pass | Hansheng |
| AI labels, checked against people | **Next** | Hansheng runs the AI judge; Sheila and Bruno label 30 each |
| Calibration on those labels | To do, needs labels | Hansheng |
| Low confidence 1: is the metric wrong? | First pass done | Sheila |
| Low confidence 2: is context missing? | First pass done, strongest lead so far | Hansheng |
| Low confidence 3: does the model ignore the context? | To do, needs a GPU | Hansheng |
| Report and slides | To do | Bruno, with sections from everyone |
| Video and zip | To do | Everyone; Sheila packages the zip |

Owners and dates are proposals until everyone agrees.

## Objective A: a confidence score that means what it says

**Goal.** When the system says 0.8, about 80% of those suggestions should be acceptable to a writer.

**Why calibrate?**
- Our proposal promised a score between 0 and 1 that estimates the probability that a suggestion is acceptable.
- AUROC only tells us whether good suggestions rank above bad ones. A writer needs a score they can act on: show it, or stay silent.
- We have already seen the cost of an uncalibrated score. A token-probability cutoff meant to catch the lowest 20% on dev
  caught only 9% on test.

**First pass.** We fit a logistic map (Platt scaling) on dev and tested it on test. "Good" means ROUGE-L of at least 0.20.

| Score | Brier, raw | Brier, calibrated | ECE, raw | ECE, calibrated |
|---|---:|---:|---:|---:|
| Always predict the dev average | | 0.247 | | |
| Token probability | 0.227 | 0.228 | 0.049 | 0.063 |
| **Consistency** | 0.245 | **0.187** | 0.212 | **0.059** |

Lower is better. Token probability has a low ECE but is only slightly better than always predicting the average, because it
barely separates good from bad. So we report Brier as well as ECE, as Spiess et al. [2] recommend.

**What is missing.** ROUGE-L is not acceptability. Steps:
1. An AI judge labels all 150 dev and 150 test suggestions with [our rubric](results/ms4-labels/README.md). It must not be a
   Qwen model, because our generator is one, and it doesn't see the confidence score.
2. Sheila and Bruno each label the same 30 test suggestions, without seeing the AI labels.
3. Report agreement between the two people, and between the AI and each person. If AI–human agreement is clearly below
   human–human agreement, or under about 80%, we call the AI-label results exploratory.
4. Refit the map on dev labels. Report Brier, ECE, a reliability diagram and a risk–coverage curve on test.

**Why AI labels are reasonable.** Huang et al. [1] used GPT-4 scores as ground truth after checking them against people on
75 samples per task. The scores correlated with people at 0.76 and 0.72, against 0.48 and 0.43 for automatic metrics.
Zheng et al. [5] also report position, verbosity and self-enhancement biases in LLM judges, so we still need the human check.

**Online labels.** We found no labeled data for our exact task. RAGTruth [6] has nearly 18,000 responses with human
hallucination labels, but for other tasks. We can use a sample to test the AI judge. It can't calibrate our system.

## Objective B: explain low confidence, then fix it

**Question.** When consistency is low, what went wrong? Low and high confidence below are the bottom and top 30% *within*
each target length (43 suggestions each per split). Brackets are 95% intervals that resample papers.

Low-confidence suggestions really are worse: test ROUGE-L is 0.182, against 0.376 for high confidence.

### B1. Is the metric wrong?

*Maybe the suggestion is fine, but ROUGE-L punishes different wording.*

- **Tried:** checked low-confidence suggestions with BERTScore too.
- **Observed:** BERTScore agrees. It is 0.774 for low and 0.831 for high confidence on test. Of the 30 low-confidence test
  suggestions with poor ROUGE-L, only 4 have an above-median BERTScore (8 of 34 on dev).
- **So far:** the metric explains a few cases, not most. Both metrics compare with one reference, so they could share a blind spot.
- **Next:** use the AI and human labels. What share of low-ROUGE suggestions are acceptable? Read those cases.
- **Fix if true:** calibrate on acceptability, not ROUGE-L.

### B2. Is context missing?

*Maybe the model never received the information it needed.*

- **Tried:** measured how many of the author's content words appear in the retrieved passage, and anywhere earlier in the paper.
- **Observed:**

| Test, share of the author's content words | Low confidence | High confidence | High − low |
|---|---:|---:|---|
| In the retrieved passage | 16% | 31% | [+6, +24] points |
| In the prefix or passage | 28% | 42% | [+2, +26] points |
| Anywhere earlier in the paper | 61% | 66% | [−5, +16] points |

  Dev agrees on the first two rows (16% vs 32% in the passage). On dev the third gap is also clear (60% vs 72%).
  Retrieval adds only +0.010 ROUGE-L for low confidence, against +0.063 for high (test, frozen model).
- **So far:** this is the strongest lead. In low-confidence cases the passage holds about half as many of the words the author used, while
  many of those words appear elsewhere in the paper. The BM25 score doesn't reveal this (22.9 vs 22.6).
- **Caution:** shared words are not evidence for a claim. In MS3, earlier paragraphs fully supported only 3 of 27 missed claims.
- **Next:** label whether each passage is *sufficient*, following Joren et al. [3]. For low-confidence dev cases, generate again with
  (a) the top 3 passages in a larger budget, (b) the neighbors of the top passage, (c) a random passage, and
  (d) the best passage chosen using the answer. (d) is an upper bound, not a usable system.
- **Fix if true:** retrieve more only when confidence is low. If (d) doesn't help either, the information isn't in the paper, and the
  system should stay silent.

### B3. Does the model ignore the context?

*Maybe the passage was useful, but the model didn't use it.*

- **Tried:** nothing yet.
- **Next:** measure the share of attention on the passage, the prefix and the generated text, as in Lookback Lens [4]. Attention alone doesn't
  prove use, so also remove or swap the passage and measure how much the output probability changes. Split cases
  by "passage useful or not" and "passage used or not".
- **Fix if true:** context-aware decoding [7], which strengthens the passage's effect, on low-confidence cases only.

### What didn't explain low confidence

We found no clear difference in prefix length, section (introduction or not), or whether the author's text contains a number or
citation. With 43 suggestions per group, small effects could be missed.

### How we decide

Choose the fix on dev and run test once for it. We have already looked at the test groups above, so call those
observations exploratory. Earlier fixes also stay in the report: the 7B handoff and consensus choice gave no significant test gain.

## Our closest paper

**Huang et al. (2024), *Calibrating Long-form Generations from Large Language Models* [1].**
⚠️ *To confirm: the proposal PDF cites no papers, so this is our best match to the calibration paper from our literature review.*

| | Huang et al. | Us |
|---|---|---|
| Task | Long-form question answering and summarization | Scientific paragraph completion |
| Confidence | Agreement between samples, and self-evaluation | Agreement between samples works best; self-evaluation was unreliable |
| Context | Relevant documents improved 2 of 3 calibration measures; random ones helped less | Low confidence goes with passages that miss the author's words |
| Handing off to a larger model | Helped (Llama-2-13B to GPT-4) | No significant gain (our 1.5B to Qwen 7B) |
| **What we add** | | Why confidence is low (metric, context or attention), and a fix for the cause we find |

**Where does low confidence usually happen?** Joren et al. [3] separate two cases: the context is insufficient, or the model
fails to use it. They find that smaller models often fail even when the context is sufficient. That is why we test both B2 and B3.

## Schedule

| Day | Work |
|---|---|
| Mon, Dec 14 | 30 human labels each (Sheila, Bruno). AI labels, then more-context and attention runs (Hansheng). Report set up in LaTeX (Bruno) |
| Tue, Dec 15 | Calibration on labels and low-confidence results (Hansheng). Metric check and error analysis (Sheila). Report and slide drafts (Bruno) |
| Wed, Dec 16 | No new experiments. Finish the report, record the video, build the zip (Sheila) |
| Thu, Dec 17 | Final check and submit |

**If time runs short,** do them in this order: labels and calibration, B2, B1, B3. B3 can be future work.

## How to write up each exploration

1. We expected … because …
2. We tried …
3. We observed … (number, interval, one real example)
4. So next we …

## Reproduce the first pass

`python scripts/explore_ms4_low_confidence.py` runs on a CPU and writes `results/ms4-lowconf/low-confidence-exploration.json`.

## References

1. Huang et al. (2024). [Calibrating Long-form Generations from Large Language Models](https://aclanthology.org/2024.findings-emnlp.785/). Findings of EMNLP.
2. Spiess et al. (2025). [Calibration and Correctness of Language Models for Code](https://arxiv.org/abs/2402.02047). ICSE.
3. Joren et al. (2024). [Sufficient Context: A New Lens on Retrieval Augmented Generation Systems](https://arxiv.org/abs/2411.06037). arXiv:2411.06037.
4. Chuang et al. (2024). [Lookback Lens: Detecting and Mitigating Contextual Hallucinations in Large Language Models Using Only Attention Maps](https://arxiv.org/abs/2407.07071). EMNLP.
5. Zheng et al. (2023). [Judging LLM-as-a-Judge with MT-Bench and Chatbot Arena](https://arxiv.org/abs/2306.05685). NeurIPS Datasets and Benchmarks.
6. Niu et al. (2023). [RAGTruth: A Hallucination Corpus for Developing Trustworthy Retrieval-Augmented Language Models](https://arxiv.org/abs/2401.00396). arXiv:2401.00396.
7. Shi et al. (2023). [Trusting Your Evidence: Hallucinate Less with Context-aware Decoding](https://arxiv.org/abs/2305.14739). arXiv:2305.14739.
