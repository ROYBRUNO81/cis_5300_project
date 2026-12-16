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
| Calibrated length: show less instead of nothing | Done. **Helps more requests** on test: 41% instead of 17%. Whether it is worth the extra mistakes depends on the judge | Hansheng |
| Predict 10 words at a time, with a new search or a corrected start | Done. **Neither helps on test** | Hansheng |
| Trained confidence score (14B probe, 3,582 labels) | Done. **Best result:** test AUROC 0.870 vs 0.795 before | Hansheng |
| Second AI judge on all 554 texts | Done. 93% agreement on test | Hansheng |
| Metrics vs acceptability: ROUGE-L, BERTScore, BLEURT, key-detail F1, AlignScore (Grace) | Done. **AlignScore best (0.70 vs 0.65 ROUGE-L), the only one that catches the invented grant number, but not established; the trained probe beats all (0.84)**. See [MS4_METRICS_AND_DISPLAY.md](MS4_METRICS_AND_DISPLAY.md) | Bruno |
| Showing confidence to the writer: calibration, bands, risky words (Grace) | Done. **Band track records hold on test; flagged texts 16% acceptable vs 46%** | Bruno |
| Third judge from another company (GPT-5.5), known-answer audit, judge correction | Done. **Kappa 0.73 to 0.78 with Claude; every main result holds; true acceptance about 20 to 33%** | Bruno |
| Word-level uncertainty from samples | Done. **Negative: flags 59% of good texts, points at random words** | Bruno |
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
That shows the judge is consistent, not that it is right. So a second model, `claude-sonnet-5-5`, independently labeled the same 554 texts (all suggestions
and their cuts). The two agree on 96% of dev and 93% of test (kappa 0.91 and 0.83). See [Do the results depend on the judge?](#do-the-results-depend-on-the-judge).
**No person has labeled these suggestions**, and the two judges come from the same company, so they can share mistakes. The report must say so. LLM judges have known biases [5].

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
[−0.044, +0.070] and [−0.032, +0.108] (Lookback ratio [6]).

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
  MS3, where earlier paragraphs fully supported only 3 of 27 missed claims. **So more retrieval is not the fix.** Objective C tests another one: showing less.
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

## Objective C: use calibrated confidence to decide how much to show

More context didn't fix low confidence, so we asked a different question: when the full suggestion can't be trusted, is a shorter one still useful?

- **Expected:** long suggestions start well and drift, so their first words may be worth keeping.
- **Tried:** cut every 30- and 60-word suggestion to its first 10 (and 30) words, and had Claude label all lengths in mixed batches (281 dev and 273 test texts).
- **Observed, where suggestions go wrong:**

| Test, words asked for | First 10 acceptable | First 30 | All 60 |
|---|---:|---:|---:|
| 10 (59 requests) | 51% | | |
| 30 (59) | 51% | 19% | |
| 60 (32) | 44% | 16% | 6% |

  The start is about equally good whatever length was asked for. Cutting to 10 words raises the acceptable rate on test by 34 points [+24, +45]. Part of this is
  simply that 10 words leave less room for a mistake.
- **Then we built a decision rule, fixed before any cut was labeled.** Showing *k* words counts as +*k* if acceptable and −*k* if not, so the expected value
  is *k*(2p − 1), where p is the calibrated probability. Show the length with the highest positive value, or nothing. This works only if p is
  calibrated. Dev cross-validation chose the score: length + numbers supported + P(True) 7B with samples.

| Test policy | Requests with a suggestion | Acceptable when shown | Requests helped | Value per request |
|---|---:|---:|---:|---:|
| Always show everything | 100% | 29% | 29% | −18.5 |
| Always show 10 words | 100% | 49% | 49% | −0.1 |
| Full length or nothing | 27% | 61% | 17% | +0.1 |
| **Calibrated length** | **67%** | **61%** | **41%** | **+1.5** |

1. **Showing less helps more requests than staying silent.** With our main judge, against full length or nothing, our primary comparison, it helps 24 points more requests [+17, +31] with equally reliable
   suggestions. Value per request rises by 1.3 [+0.2, +2.7].
2. **Confidence adds something beyond being short.** Against always showing 10 words, value rises by 1.6 [+0.7, +2.4]. The 10-word suggestions it hides are
   acceptable 26% of the time; the ones it shows, 61%. It does help fewer requests (41% vs 49%), in exchange for fewer bad ones (26% vs 51%).
3. **On these cuts, the score clearly beats length:** Brier 0.173 vs 0.198, difference [−0.045, −0.003]; AUROC 0.804 vs 0.702.
4. **In practice it means "10 words or nothing".** On test it never chose 30 or 60 words.
5. **It is overconfident at the top.** Among 10-word suggestions it scores above 0.7, it predicts 77% on average but only 62% are acceptable (52 cases). So it can't yet
   support a stricter promise: if a bad suggestion costs twice as much, the value on test is −0.7, worse than showing nothing.
6. **What gets through:** of 39 bad suggestions shown, 21 make a wrong claim and 8 invent a detail. They are fluent and on topic. *Example:* the author lists
   ablations, "attention matrix sharing, head dimension," and our system adds "and KV cache size". The author wrote "and nonlinearity choice".

**What this means:** when confidence in the full text is low, offer the first 10 words if their own score passes, and otherwise stay silent.
**The second judge is less positive about point 1:** see below.
**Limits:** AI labels, a simple value formula, cuts at a fixed word count, and test examples we had already studied. If a bad suggestion costs only half as much, showing 10 words every
time does about as well on test.

### Do the results depend on the judge?

We recomputed the main results on test with each judge's labels, refitting the calibration on dev each time. "Strict" counts a suggestion as acceptable only if both judges accept it.

| Test result | Opus (main) | Sonnet | Strict |
|---|---:|---:|---:|
| Full suggestions acceptable | 29% | 25% | 23% |
| ROUGE-L at least 0.20 but unacceptable | 64% | 67% | 69% |
| Length alone, AUROC | 0.688 | 0.739 | 0.737 |
| Length + P(True) 7B, AUROC | 0.800 | 0.824 | 0.824 |
| Its gain over length | [+0.06, +0.17] | [+0.03, +0.14] | [+0.03, +0.14] |
| Requests helped: calibrated length vs full or nothing | 41% vs 17% | 33% vs 15% | 32% vs 13% |
| Acceptable when shown: the same two | 61% vs 61% | 54% vs 59% | 52% vs 54% |
| Gain in value per request: calibrated length vs full or nothing | **[+0.2, +2.7]** | [−0.9, +0.9] | [−0.8, +1.8] |
| Gain in value per request: calibrated length vs always 10 words | [+0.7, +2.4] | [+0.7, +3.1] | [+0.5, +2.6] |
| 10-word scores above 0.7: predicted vs actual | 77% vs 62% | 77% vs 59% | 77% vs 62% |

- **These hold with every set of labels:** ROUGE-L often rewards unacceptable text, suggestions drift as they get longer, P(True) 7B adds to length, the score beats always showing 10 words,
  and the score is overconfident at the top.
- **This one doesn't fully hold:** calibrated length helps about twice as many requests under every judge, but it also shows more bad suggestions. Its net value over full length or
  nothing is clear only with Opus. So we claim "helps more requests", not "better overall".
- The Opus column uses the labels made for Objective C, so it differs slightly from the Objective A table.

### Predict 10 words at a time (Extension 4)

- **Why:** on test, a good first 10 words still leads to an acceptable 30 only 15 of 44 times, and a bad start almost never recovers (1 of 47). Our decoding is greedy,
  so continuing in steps changes nothing by itself: plain continuation repeated the saved words 11–20 in 84 of 91 test requests. Something new has to happen between steps.
- **Tried:** predict words 11–20 after the system's own first 10 words or the author's, which simulates a writer who corrects the suggestion. Each is run with the original passage
  and with a new BM25 search, whose query is the 10 words just written plus a draft of the next 10, as in FLARE [9] and RepoCoder [10]. The new search changed the passage in
  46 of 91 test requests. The rules were fixed before any result. Labels: Opus, checked by Sonnet (89% agreement on these harder items).
- **Observed (test, 91 requests for 30 or 60 words):**

| Words 11–20 acceptable | Opus | Sonnet |
|---|---:|---:|
| First 10 words (for comparison) | 48% | 43% |
| After the system's own first 10 | 43% | 45% |
| The same, with a new search | 45% | 48% |
| After the author's first 10 | 38% | 44% |
| Words 21–30 after the author's first 20 | 33% | 33% |

1. **A new search doesn't help clearly.** Dev chose it (+5 points [−1, +11]), but on test it gives +2 [−7, +12] (Sonnet: +3 [−4, +11]). Searching only when the draft's token
   probability is low gives the same picture.
2. **Correcting the start doesn't help the next step.** The author's start instead of the system's: −4 points [−21, +12] on test (Sonnet: −1 [−15, +12]).
   So the next words are no better when the text before them is right.
3. **Each 10-word step is acceptable about 40% of the time, but a long suggestion has to get every step right.** That is why 30 words are acceptable only 19% of the time. Errors add
   up across steps more than they cause each other.
4. **So short steps with a confidence check on each are the right design** (Objective C), but extra steps or searches don't raise quality on their own.

**Limits:** 91 test requests; AI labels only; the author's words are a best case for a correction; the judges agree less on these items. A detail found only in a new passage is
judged with that passage shown.

### Diagnose, fix, repeat: a trained confidence score (Extension 5)

Our best score was still too confident when it was wrong, so we looped: find the reason, fix it, measure again. The fixes follow Kadavath et al. [3].

| Round | Diagnosis | Fix | Dev AUROC | Dev Brier |
|---|---|---|---:|---:|
| Start | | Length + P(True) 7B | 0.790 | 0.169 |
| 1 | Missing context isn't the limit: knowing which passages hold the answer gives less than P(True) 7B on test (with length, 0.757 vs 0.795). Most confident mistakes are wrong claims, so the evaluator can't verify, and 150 labels is little to learn from | Train a linear probe on the 7B's hidden state, with 1,182 AI-labeled suggestions from train papers | 0.813 | 0.170 |
| 2 | The probe ranks better but is miscalibrated: 21% of its training suggestions are acceptable, 33% of ours on dev | Recalibrate on dev | 0.808 | 0.163 |
| 2 | The evaluator may be too small | 14B evaluator, same probe and recalibration | 0.873 | 0.138 |
| 3 | The probe was still improving with more labels (dev AUROC 0.742 with 148, 0.813 with 1,182) | 2,400 more labels, 3,582 in total | **0.892** | **0.128** |

The rule was the lowest dev Brier. It chose the last row. **Test, full suggestions:**

| Score | AUROC | Brier |
|---|---:|---:|
| Length | 0.693 | 0.172 |
| Length + P(True) 7B (previous best) | 0.795 | 0.156 |
| Length + P(True) 14B, not trained | 0.754 | 0.167 |
| **Trained 14B probe** | **0.870** | **0.122** |
| Gain over length | [+0.089, +0.270] | [−0.079, −0.023] |
| Gain over length + P(True) 7B | [+0.004, +0.155] | [−0.062, −0.007] |

1. **Training is what helped.** A bigger evaluator alone looked great on dev (0.873) but not on test (0.754). The trained probe held on both.
2. **The overconfidence is mostly gone.** For 10-word suggestions scored above 0.7, the old score predicted 77% and got 62%. The new one predicts 85% and gets 82% (44 cases).
3. **It finally separates good from bad at the same length.** On first-10-word texts, AUROC rises from 0.698 to 0.830, [+0.045, +0.219].
4. **It holds with the second judge:** on the same texts, 0.675 to 0.820 with Sonnet's labels, [+0.072, +0.212], although the probe only saw Opus labels.
5. **What the writer sees is more reliable.** With the Objective C rule:

| Test policy | Requests with a suggestion | Acceptable when shown | Requests helped | Value per request |
|---|---:|---:|---:|---:|
| Always show everything | 100% | 29% | 29% | −18.5 |
| Always show 10 words | 100% | 49% | 49% | −0.1 |
| Old score, calibrated length | 67% | 61% | 41% | +1.5 |
| **New score, calibrated length** | **52%** | **72%** | **37%** | **+1.9** |
| The same with Sonnet: old → new | 62% → 47% | 54% → 70% | 33% → 33% | +0.8 → +2.2 |

   The new policy clearly beats always showing 10 words: [+0.1, +3.9]. Its value over the old policy isn't established: [−1.1, +2.1].

**Limits.** The test set has been used many times, and we had seen some round 1 and 2 test numbers before round 3. The probe learns what Claude accepts, not what people accept. Its training
suggestions come from our frozen MS3 system. It needs a 14B model to score a 1.5B model's text, so it is a costly check.

**What we covered from Kadavath et al.:** P(True), showing samples, evaluator size (1.5B, 7B, 14B), training on labels, calibration, transfer across domains (test AUROC 0.81 NLP, 0.89 ML, 0.94 CV) and the
effect of source material. **Not covered:** P(IK) itself, which predicts success from the question alone. Our probe also sees the suggestion, so it is closer to a trained P(True). The 32B was dropped because
its download was too slow.

### Metrics, showing confidence, and checking the judges (Extensions 6 to 9)

Full write-up: [MS4_METRICS_AND_DISPLAY.md](MS4_METRICS_AND_DISPLAY.md).

- **Extension 6, metrics:** at telling acceptable from unacceptable text of the same length (test AUROC), BERTScore (0.58), BLEURT (0.58) and key-detail F1 (0.50) are no better than ROUGE-L (0.65). A fact-checking metric, AlignScore, is best (0.70) and the only one that catches the invented grant number, but its gain over ROUGE-L isn't established. The trained probe, which never sees the author's text, scores 0.84 against 0.61 for ROUGE-L on the same full suggestions.
- **Extension 7, showing confidence:** the writer sees a band and its dev track record: likely fine 77%, check it 65%, hidden 16%. On test these are 91%, 67% and 14%. Numbers and names that aren't in the source are highlighted: flagged texts are acceptable 16% of the time against 46% for the rest.
- **Extension 8, the judges:** GPT-5.5 labeled all 554 texts with the same rubric. It agrees with the Claude judges 88 to 90% of the time (kappa 0.73 to 0.78), and every main result holds on its labels, including the probe (0.82), which never saw them. A known-answer audit shows GPT accepts 98% of faithful paraphrases but lets through 13 to 20% of single swapped details. Correcting for judge error puts the true acceptance rate at about 20 to 33%.
- **Extension 9, word-level uncertainty:** highlighting words the model rarely repeats across its own samples flags 59% of acceptable texts, and the highlights are no better than random words. We keep the number-and-name highlight.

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
| Mon, Dec 14 | Extension 3 and calibrated length (done); start the report | Nothing | Nothing |
| Tue, Dec 15 | Analyze results; draft the report, including error analysis | Nothing | Nothing |
| Wed, Dec 16 | Finish the report; draft slides; build the zip | Review the error analysis; choose 2–3 examples | Polish the slides |
| Wed evening | Record the video together | Record | Record |
| Thu, Dec 17 | Submit | Final read | Final read |

**Experiments are finished.** What's left is the report, the slides and the video.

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
- `python scripts/analyze_ms4_labels.py`: acceptance rates, causes and how consistent the judge is.
- `python scripts/analyze_ms4_signals.py`: the confidence score table. Its inputs come from `ms4-self-eval.py` and `ms4-nli.py`, run on the Jetson.
- `python scripts/label_ms4_cuts.py dev`, then `test`, then `python scripts/analyze_ms4_cuts.py`: Objective C. P(True) on the cuts comes from `ms4-self-eval.py --cut 10` and `--cut 30`, run on the Jetson.
- `python scripts/label_ms4_next_step.py dev` (and `test --again`, and both again with `--judge claude-sonnet-5-5`), then `python scripts/analyze_ms4_next_step.py`: Extension 4.
- `python scripts/analyze_ms4_trained.py`, then `python scripts/analyze_ms4_trained_policy.py`: Extension 5. The hidden states (`*.npz`) are too large for GitHub; make them with `ms4-self-eval.py --hidden`.
- `python scripts/check_ms4_judges.py`: compares the two judges and recomputes the main results.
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
9. Jiang et al. (2023). [Active Retrieval Augmented Generation](https://arxiv.org/abs/2305.06983) (FLARE). EMNLP.
10. Zhang et al. (2023). [RepoCoder: Repository-Level Code Completion Through Iterative Retrieval and Generation](https://arxiv.org/abs/2303.12570). EMNLP.
