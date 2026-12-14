# MS4 planning

Last updated: Monday, December 14, 2026. MS4 is due **Thursday, December 17**.
Update the status table when something changes. Methods and finished results are in [MS4_README.md](MS4_README.md).

## Where we are

| Work | Status | Owner |
|---|---|---|
| Retrieval: BM25, controls, LoRA | Done | Hansheng, Sheila |
| Confidence signals compared, using ROUGE-L as "good" | Done | Hansheng |
| AI labels for all 300 dev and test suggestions | Done | Hansheng (Claude as judge) |
| Confidence scores compared: token probability, P(True), NLI, sample agreement, number check | Done. **Self-evaluation works best; NLI doesn't work** | Hansheng |
| Cause 1: is the metric wrong? | **Yes.** ROUGE-L often rewards unacceptable suggestions | Hansheng |
| Cause 2: is context missing? | **Often, but retrieving more from the paper didn't fix it** on test | Hansheng |
| Cause 3: does the model ignore good context? | **No.** It uses relevant passages, and pushing it harder made things worse | Hansheng |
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

**What we compared.** Our literature review promised three scores: average token probability, P(True) and an NLI evidence check. We added
sample agreement and a check for unsupported numbers.

- **P(True)**, from Kadavath et al. [3]: show a model the suggestion, ask "could the author keep it?", and read the probability of "True". We give 4 labeled
  dev examples, never from the same paper. "With samples" also shows 5 of the system's other sampled suggestions.
- **NLI evidence check:** does the passage or prefix entail the suggestion?
- **Number check:** does every number in the suggestion appear in the prefix or passage?

**What we found.** Only 33% of dev and **27% of test suggestions are acceptable**: 49% of 10-word ones, 17% of 30-word and 6% of 60-word. So
length is a strong baseline that every score must beat. Maps are fit on dev and tested on test.

| Score | Test AUROC alone | Test AUROC with length | Gain over length |
|---|---:|---:|---|
| Length only | 0.693 | – | – |
| Token probability | 0.480 | 0.718 | [−0.025, +0.090] |
| NLI entailment | 0.452 | 0.692 | [−0.042, +0.040] |
| Numbers supported | 0.583 | 0.724 | [−0.032, +0.082] |
| Sample agreement | 0.680 | 0.748 | [−0.001, +0.114] |
| P(True), 1.5B | 0.602 | 0.726 | [−0.006, +0.075] |
| P(True) with samples, 1.5B | **0.721** | 0.756 | **[+0.017, +0.112]** |
| P(True), 7B | 0.666 | 0.795 | **[+0.046, +0.154]** |
| P(True) with samples, 7B | 0.650 | **0.800** | **[+0.040, +0.171]** |

1. **Self-evaluation is the most useful score.** It is the clearest gain over length. Kadavath et al.'s idea carries over to writing.
2. **Showing samples helps the small model**: +0.139 on dev [+0.046, +0.229] and +0.119 on test [+0.035, +0.215]. It does nothing for the 7B.
3. **NLI doesn't work here.** It is at chance. Good suggestions usually add something new, so the source text rarely entails them.
4. **An unsupported number is a warning sign.** None of the 29 flagged dev suggestions and 6 of 40 flagged on test are acceptable, yet 22 of those 40
   have ROUGE-L of at least 0.20. The rubric also mentions unsupported numbers, so part of this is by design.
5. **It is weakest in computer vision.** P(True) with samples on 1.5B scores 0.78 on NLP, 0.78 on ML and 0.61 on CV, with 50 test suggestions each.

**The score we would ship**, chosen by cross-validation on dev only: length + token probability + numbers supported + P(True) 7B. On test it
has AUROC 0.757 and Brier 0.169, against 0.172 for length and 0.201 for always predicting the dev average. If we show only the
most confident 30%, **56% are acceptable instead of 27%** (length alone gives 47%). But its gain over length isn't established: AUROC [−0.019, +0.144], Brier [−0.038, +0.034].

**Read these as exploratory.** We compared nine scores on 150 examples that we had already studied, and the labels come from Claude.

**Also tried:** agreement across passages, as REPLUG [1] suggests, and attention on the passage. Neither clearly adds to length on test: AUROC gains are
[−0.044, +0.070] and [−0.032, +0.108] (Lookback ratio [6]). **Next:** rerun everything once the human labels are in.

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
- **Then we tried giving it other context** on the 43 low-confidence dev cases. Claude labeled all versions in mixed batches without knowing which was which:

| Context, dev low confidence | Acceptable | Change from current system |
|---|---:|---|
| BM25 top 1 (current system) | 28% | |
| No passage | 19% | [−19, 0] points |
| One random passage | 19% | [−23, +3] |
| Three random passages | 19% | [−21, +2] |
| Top 1 and its neighbors | 28% | [−11, +11] |
| "Oracle": passage sharing most words with the answer | 26% | [−14, +10] |
| **BM25 top 3** | **33%** | [−5, +13] |

- **Relevance matters, not just more text:** top 3 beats three random passages by 14 points [+2, +25] on dev.
- **But the fix failed on test.** Our rule chose top 3. On the 28 low-confidence test cases it stayed at **25%, the same as the current system**: 2 fixed,
  2 broken, [−15, +15]. We keep top 1.
- **What this means:** more text from the same paper rarely helps, and even the oracle didn't. The missing content is probably not in the earlier text at all, which fits
  MS3, where earlier paragraphs fully supported only 3 of 27 missed claims. **So when confidence is low, the system should stay silent.**
- **Limits:** with 28 and 43 cases we could miss a modest gain. The oracle matches words, so it may not find the best passage.

### Cause 3: does the model ignore good context? No

- **Expected:** with the needed content in front of it, the model should succeed.
- **Tried:** looked only at suggestions whose passage and prefix contain everything needed.
- **Observed:** 12 of 21 on test and 9 of 25 on dev were still unacceptable. Joren et al. [4] also find that smaller models often fail with
  sufficient context.
- **Then we removed or swapped the passage** and measured how the probability of the *author's real text* changed (log-probability per token):

| Test | Passage instead of none | Passage instead of a random one |
|---|---:|---:|
| Nothing needed is in the source text (76) | +0.05 | −0.02 |
| Some (53) | +0.19 | +0.11 |
| Everything (21) | **+0.60** [+0.36, +0.85] | **+0.53** [+0.29, +0.77] |

  So the model does use a passage when it is relevant. Dev agrees (+0.80 and +0.49 with everything).
- **Attention doesn't explain the failures.** When everything needed was there, attention on the passage was the same for unacceptable and acceptable test
  suggestions (0.42 and 0.40 of an even share). Dev hinted at a difference (0.36 and 0.43), but it didn't repeat on test.
- **Pushing it harder backfired.** Context-aware decoding [7] cut acceptable suggestions from 28% to 16% on low-confidence dev cases, [−23, −3] points:
  none fixed, 5 broken. We only tried strength 0.5.
- **What this means:** the model reads the passage but still gets details wrong. That points to the 1.5B model's ability, not its attention. We haven't
  tested that directly.

### What errors look like

On test, the main problem among the 109 unacceptable suggestions is a wrong claim (55), invented details (29), repetition (15), generic text
(6) or a misplaced copy of the passage (4).

### How we decide

The rule was fixed in advance: among top 3, neighbors and context-aware decoding, take the one with the most acceptable suggestions on
low-confidence dev cases, then label test once for that fix. If none beats the current system, we keep it. With 43 dev cases, only a large gain will be clear. We have already looked at the test results above, so they are exploratory. The earlier
attempts stay in the report: the 7B handoff and consensus choice gave no significant ROUGE-L gain on test.

## Literature we build on

| Review section | Paper | How we use it |
|---|---|---|
| 1. Retrieval | REPLUG, Shi et al. (2024) [1] | Frozen model plus retrieved text; relevance matters; disagreement across passages as a confidence signal |
| 2. Text completion | ScholarCopilot, Wang et al. (2025) [2] | Same setting, academic writing. It doesn't test whether confidence predicts acceptability; we do |
| 3. Confidence and calibration | Language Models (Mostly) Know What They Know, Kadavath et al. (2022) [3] | P(True) is one of our scores. We test it on open-ended writing, with a much smaller model |

**What we add to Kadavath et al.** They study questions with clear right answers and models up to 52B parameters. We ask whether a
*writer* would accept open-ended text from a 1.5B model, then ask *why* confidence is low and whether more context fixes it. They also found that a
relevant article in the context raises confidence, which is the link to our Cause 2. Huang et al. [8] is useful related work on
calibrating longer answers.

## Schedule

Sheila is unavailable Monday and Bruno is unavailable Tuesday, so their work is light and Hansheng takes the rest.

| Day | Hansheng | Sheila | Bruno |
|---|---|---|---|
| Mon, Dec 14 | Extension 3 run and evaluated (done); start the report | Nothing | Nothing |
| Tue, Dec 15 | Analyze results; draft the report, including error analysis | Label 30 (about 45 min) | Nothing |
| Wed, Dec 16 | Finish the report; draft slides; build the zip | Review the error analysis; choose 2–3 examples | Label 30 (about 45 min); polish the slides |
| Wed evening | Record the video together | Record | Record |
| Thu, Dec 17 | Submit | Final read | Final read |

**Experiments are finished.** What's left is the human check, the report, the slides and the video.

## How to write up each exploration

What we expected, what we tried, what we observed (number, interval, one real example), and what we did next.

## Rerun the Extension 3 notebook (already done December 14)

1. Open [MS4_Ext3_Context_Attention.ipynb](notebooks/MS4_Ext3_Context_Attention.ipynb) in Colab with a GPU, signed in to the Drive that holds the LoRA adapter.
2. Choose *Run all* and allow Drive access. If it disconnects, run all again; finished work is kept.
3. Save it with outputs over the file in `notebooks/`, then run:

```
python scripts/import_ms3_colab.py notebooks/MS4_Ext3_Context_Attention.ipynb --output results/ms4-context
python scripts/label_ms4_contexts.py dev
python scripts/analyze_ms4_context.py                      # prints chosen_fix
python scripts/label_ms4_contexts.py test --only <chosen fix>
python scripts/analyze_ms4_context.py
```

## Reproduce

- `python scripts/label_with_claude.py acceptable dev`: AI labels. Use `sufficiency` for passages, and `test` or `repeat` for the other sets.
- `python scripts/analyze_ms4_labels.py`: acceptance rates, causes and rater agreement. Rerun it after the human sheets are filled in to get agreement.
- `python scripts/analyze_ms4_signals.py`: the confidence score table. Its inputs come from `ms4-self-eval.py` and `ms4-nli.py`, run on the Jetson.
- `python scripts/explore_ms4_low_confidence.py`: the earlier version, using ROUGE-L as "good".

## References

1. Shi et al. (2024). [REPLUG: Retrieval-Augmented Black-Box Language Models](https://aclanthology.org/2024.naacl-long.463/). NAACL.
2. Wang et al. (2025). [ScholarCopilot: Training Large Language Models for Academic Writing with Accurate Citations](https://arxiv.org/abs/2504.00824). arXiv:2504.00824.
3. Kadavath et al. (2022). [Language Models (Mostly) Know What They Know](https://arxiv.org/abs/2207.05221). arXiv:2207.05221.
4. Joren et al. (2024). [Sufficient Context: A New Lens on Retrieval Augmented Generation Systems](https://arxiv.org/abs/2411.06037). arXiv:2411.06037.
5. Zheng et al. (2023). [Judging LLM-as-a-Judge with MT-Bench and Chatbot Arena](https://arxiv.org/abs/2306.05685). NeurIPS Datasets and Benchmarks.
6. Chuang et al. (2024). [Lookback Lens](https://arxiv.org/abs/2407.07071). EMNLP.
7. Shi et al. (2023). [Trusting Your Evidence: Hallucinate Less with Context-aware Decoding](https://arxiv.org/abs/2305.14739). arXiv:2305.14739.
8. Huang et al. (2024). [Calibrating Long-form Generations from Large Language Models](https://aclanthology.org/2024.findings-emnlp.785/). Findings of EMNLP.
