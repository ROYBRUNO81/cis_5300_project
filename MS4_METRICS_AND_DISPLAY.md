# MS4: which metric tracks acceptability, how far to trust the AI judges, and how to show confidence to the writer

Last updated: Wednesday, December 16, 2026. Bruno. Builds on [PLANNING.md](PLANNING.md) (Extensions 3 to 5).

Grace asked two things we had not yet answered with the AI labels:

1. **Metrics.** Do ROUGE-L and BERTScore penalize a continuation that is vague or gets a detail wrong, and do other metrics do better?
2. **Showing confidence.** How can the system present its own confidence to the writer, and can the writer trust what it shows?

Both answers rest on AI labels, so we also measured the judges themselves (Extension 8).

No person labeled anything. The labels come from three blind AI judges:
- Claude Opus 5.5, the main judge;
- Claude Sonnet 5.5;
- GPT-5.5, added here so that one judge comes from another company.

All three use the same rubric. "Strict" means both Claude judges accept; "majority" means at least two of the three accept. Brackets are 95% intervals that resample papers.

| | Question | Short answer |
|---|---|---|
| Ext. 6 | Does any reference metric track acceptability? | AlignScore is the best (0.70 vs 0.65 for ROUGE-L), and the only one that catches the invented grant number, but its gain over ROUGE-L isn't established. All are far below the trained confidence score (0.84) |
| Ext. 7 | Can the writer be shown trustworthy confidence? | Yes: bands with a dev track record that holds on test, and highlighted unsupported numbers and names |
| Ext. 8 | How much do the AI labels themselves bias the results? | A judge from another company agrees well and every main conclusion holds on its labels. Correcting for judge error puts the true acceptance rate at about 20 to 33% |
| Ext. 9 | Can the model's own samples show which ordinary words are risky? | No. Our rule flags most texts, good ones included, and points at the wrong words |

## Extension 6: do reference metrics track what a writer would accept?

**Expected.** ROUGE-L rewards shared words, so it should miss wrong details. A metric trained on human ratings (BLEURT), a direct check of details (key-detail F1), or a fact-checking model (AlignScore) should do better.

**Tried.** We scored all 554 labeled texts (dev 281, test 273: every full suggestion of the final system plus its first 10 and 30 words) against the author's next words:

| Metric | What it measures |
|---|---|
| ROUGE-L F1 | Longest shared word sequence (stemmed), same scorer as MS2 |
| BERTScore F1 | Similarity of contextual embeddings (DistilBERT, 5 layers), same settings as MS2 |
| BLEURT | Learned metric fine-tuned on human quality ratings (Sellam et al., 2020); `Elron/bleurt-large-512` |
| Key-detail F1 | Overlap of numbers, acronyms and names with the author's text (ours, MS3). Undefined when the author's text has none (about 30% of texts) |
| **AlignScore vs author** | Is each sentence of the suggestion supported by the author's text? RoBERTa-large trained on many fact-alignment tasks (Zha et al., 2023); official checkpoint and scoring |
| AlignScore vs source | The same check against the prefix and retrieved passage. It needs no answer, so it is a confidence signal, not a metric |

The rules were set before any result. The main measure is **AUROC within the same length**: among pairs of one acceptable and one unacceptable text with the same number of words, how often the metric scores the acceptable one higher. Pooling lengths would reward a metric for liking short texts, since length alone predicts acceptability. 0.5 is a coin flip. Full ROUGE-L and BERTScore values match Hans's saved scores exactly.

**Observed.**

| Test, AUROC within same length | All 273 texts, Opus | Sonnet | GPT | Full suggestions (150), Opus | Change from ROUGE-L, all texts, Opus | Same, GPT |
|---|---:|---:|---:|---:|---|---|
| ROUGE-L | 0.650 | 0.687 | 0.641 | 0.607 | | |
| BERTScore | 0.579 | 0.617 | 0.564 | 0.530 | [−0.119, −0.023] | [−0.128, −0.025] |
| BLEURT | 0.575 | 0.634 | 0.575 | 0.530 | [−0.142, −0.004] | [−0.124, −0.009] |
| Key-detail F1 (where defined) | 0.504 | 0.587 | 0.531 | 0.390 | [−0.195, +0.013] | [−0.169, +0.055] |
| **AlignScore vs author** | **0.703** | **0.712** | **0.692** | **0.693** | [−0.027, +0.127] | [−0.034, +0.128] |
| AlignScore vs source (no answer) | 0.677 | 0.652 | 0.600 | 0.617 | [−0.093, +0.150] | [−0.156, +0.071] |
| Learned mix of the first four, fit on dev | 0.644 | 0.690 | 0.635 | 0.598 | [−0.036, +0.025] | [−0.034, +0.022] |
| *For comparison: Hans's trained 14B probe, which never sees the author's text* | | | | ***0.839*** (GPT: 0.823) | full suggestions: **[+0.097, +0.377]** | **[+0.090, +0.364]** |

1. **The usual metrics are weak judges of acceptability.** ROUGE-L is right about 65% of the time on same-length pairs. On test BERTScore and BLEURT are *worse* than ROUGE-L under both companies' judges. On dev they tie it: ROUGE-L 0.63, BERTScore 0.62, BLEURT 0.64, key-detail F1 0.56.
2. **AlignScore is the best reference metric, but only modestly.** It is first under every judge, on all texts and on full suggestions. Its gain over ROUGE-L isn't established, though: on test the interval includes zero ([−0.03, +0.13]), and on dev it ties (0.64 vs 0.63).
3. **Combining the first four doesn't help.** A logistic mix of ROUGE-L, BERTScore, BLEURT and key-detail F1 plus length, fit on dev, ties ROUGE-L on test.
4. **The confidence score beats every metric, without the answer.** Hans's trained probe sees only the prefix, passage and suggestion. Yet it ranks acceptable above unacceptable 84% of the time, against 61% for ROUGE-L and 69% for AlignScore on the same full suggestions. It holds on GPT's labels (0.82). The probe never saw those labels, so this is not because it learned one judge's taste.

**Grace's question: is a vague or wrong detail penalized?** For each error type the judge named, how often an acceptable text of the same length scores higher. Dev and test are pooled, because some error types are rare.

| Acceptable vs | Generic (20) | Invented detail (109) | Wrong claim (151) | Repetition (58) |
|---|---:|---:|---:|---:|
| ROUGE-L | 0.68 | 0.65 | 0.60 | 0.69 |
| BERTScore | 0.69 | 0.59 | 0.57 | 0.66 |
| BLEURT | 0.61 | 0.58 | 0.59 | 0.68 |
| Key-detail F1 | 0.59 | 0.51 | 0.52 | 0.58 |
| **AlignScore vs author** | 0.58 | **0.71** | **0.64** | **0.71** |

- **Vague text is penalized a little.** Every metric scores generic text lower than acceptable text, but only about two times in three. AlignScore does worst here: a vague sentence says nothing false, so a fact checker doesn't object.
- **Wrong details are barely penalized by the usual metrics.** Against invented details and wrong claims, the most common errors, ROUGE-L, BERTScore, BLEURT and key-detail F1 fall between 0.51 and 0.65. Key-detail F1 is at chance: when the author's text has details, a wrong suggestion usually shares some of them.
- **AlignScore penalizes invented details most** (0.71). It is still far from a reliable check.
- **The plan's example.** The invented grant number ("Grant No. 62073202"; the author wrote 62176153) scores ROUGE-L 0.70. Among the 150 test texts of 10 words it ranks in the top 3% by ROUGE-L, top 5% by BERTScore, top 2% by BLEURT and top 11% by key-detail F1. **AlignScore gives it 0.005**, below 61% of texts of that length. It is the only metric that sees the mistake.
- **A controlled probe shows the difference.** The reference is "we train for 30 epochs with a batch size of 256 on ImageNet".

  | Candidate | BLEURT | AlignScore |
  |---|---:|---:|
  | The same sentence | 1.06 | 1.00 |
  | **The same sentence with 90 epochs** | **0.90** | **0.002** |
  | A correct paraphrase | 0.29 | 0.68 |
  | A vague sentence | −0.90 | 0.001 |

  BLEURT punishes rewording more than a wrong number; AlignScore does the opposite.
- **Top-scored texts are mostly unacceptable.** Among the 30% of full test suggestions each metric scores highest within each length, the judge rejects:

  | Metric | Rejected |
  |---|---:|
  | AlignScore | 54% |
  | ROUGE-L | 57% |
  | BLEURT | 67% |
  | BERTScore | 70% |
  | Key-detail F1 | 83% |

**What this means.**
- ROUGE-L and BERTScore stay in the report only as word and meaning overlap, comparable with MS2 and MS3. They cannot grade quality here.
- Among reference metrics, a fact-checking metric is the right kind of fix. AlignScore is the one to report next to them, but it is not good enough to replace a judge.
- The trained confidence score is the closest thing we have to an acceptability metric, and it doesn't need the author's text.

**Limits.**
- AI labels only (see Extension 8).
- A few hundred texts per split. The cuts share papers with their full suggestions, which the intervals account for because they resample whole papers.
- AlignScore was trained on whole sentences; our 10-word cuts often stop mid-sentence.

## Extension 7: showing the writer how sure the system is

**Expected.** A writer needs three things to act on a suggestion:
- a number they can trust;
- a plain label with a track record;
- a pointer to the part most likely to be wrong.

**Tried.** We used the trained 14B probe from Extension 5 (recalibrated on dev) on the 150 full dev and test suggestions. Per-text probe scores for the 10- and 30-word cuts need Hans's hidden states, which are not in the repo. The bands and the highlight rule were fixed before looking at test.

### 1. Is the number calibrated?

| Test, 150 full suggestions | Brier | ECE (5 bins) | Highest bin: predicted → acceptable |
|---|---:|---:|---|
| Length only | 0.172 | 0.077 | 0.53 → 0.43 |
| Length + P(True) 7B | 0.156 | 0.045 | 0.65 → 0.63 |
| **Trained 14B probe** | **0.122** | 0.051 | **0.69 → 0.80** |

![Reliability on dev and test](results/ms4-display/reliability.png)

- **All three are about equally calibrated on average.** The probe's ECE is not different from that of P(True) 7B: [−0.059, +0.050].
- **What the probe adds is range.**
  - Length never says more than about 53%, and the highest 30 by P(True) 7B average only 65%.
  - The probe can say "very likely" or "very unlikely", and those statements hold on test. Its lowest 30 average 1% predicted and 3% acceptable; its highest 30 average 69% predicted and 80% acceptable.
  - That is why its Brier score is lower. For a writer, a score that only ever says "about 30%" is calibrated but useless.

### 2. A band with a track record

The writer sees a band, and how often suggestions in that band were kept on dev. The cutoffs were fixed in advance:
- below 0.5 the suggestion is hidden, which is the Objective C value rule at equal cost;
- 0.5 to 0.75 is "check it";
- 0.75 and up is "likely fine".

| Band | Dev: n, track record shown to writer | Test: n | Test: acceptable, Opus | Test: acceptable, Sonnet |
|---|---|---:|---:|---:|
| Likely fine | 22, **77%** | 11 | **91%** [77, 100] | 100% |
| Check it | 23, **65%** | 21 | **67%** [45, 86] | 57% |
| Hidden | 105, **16%** | 118 | **14%** [9, 21] | 12% |

- **The promise holds on test.** Each band's dev track record lands inside its test interval. Of the 32 test suggestions shown, 24 (75%) are acceptable to Opus and 25 (78%) to GPT, a judge whose labels the probe never saw.
- **Very little is shown.** 32 of 150 test suggestions are shown, 25 of them 10-word suggestions. This matches Objective C: in practice the system shows 10 words or nothing.

### 3. Highlighting risky words

The rule: highlight any number, acronym or name in the suggestion that appears nowhere in the prefix or the retrieved passage. This is the MS3 key-detail rule, without any reference. It was checked on all 554 labeled texts.

| | Flagged texts | Not flagged |
|---|---:|---:|
| Share of texts | 31% | 69% |
| Acceptable, Opus | **16%** | 46% |
| Acceptable, Sonnet | 15% | 43% |
| Acceptable, GPT | 16% | 47% |
| By length: 10 / 30 / 60 words (Opus) | 32% / 10% / 3% | 58% / 28% / 23% |

- **A flag is a strong warning.** Flagged texts are acceptable 30 points less often: [−38, −21]. The gap holds at every length (Opus) and under all three judges.
- **The flag usually catches invented details.** Of the 143 flagged texts that were rejected, the judge's main reason was an invented detail for 89 and a wrong claim for 35.
- **It usually points at the right word.** For flagged rejected texts, the judge's explanation names a highlighted word 43% of the time, against 21% for a random content word of the same text. In 59% of these texts it names at least one highlighted word.
- **It rarely fires on good text.** Only 14% of acceptable texts are flagged.
- **After the score has decided to show a suggestion, the flag adds little that we can measure.** Of the 32 shown test suggestions, 6 are flagged; 4 of those 6 and 20 of the other 26 are acceptable. That is too few to tell.

### What the writer would see

Three real test suggestions, chosen by a fixed rule:
- the most confident acceptable suggestion;
- the least confident "check it" suggestion that has a highlight;
- the grant-number suggestion from the plan.

![Mockup](results/ms4-display/display-mockup.png)

The grant number shows how the parts fit together:
- ROUGE-L, BERTScore and BLEURT rank it near the top;
- the confidence score hides it (29%);
- if it were shown, the invented number is exactly what the highlight would mark.

In the middle example the highlight marks the citation, while the judge's reason is the claim around it. The highlight says "check this sentence", not "this exact word is wrong".

**Limits.**
- AI labels only.
- Bands rest on 11 to 23 shown suggestions per split.
- The highlight rule ignores wrong claims that contain no number or name. Extension 9 tried to cover those and failed.
- The probe needs a 14B model to score a 1.5B model's text.

## Extension 8: how much do the AI judges bias our results?

**Expected.** Both earlier judges are Claude models, so they could share blind spots. A judge from another company should disagree more, and correcting for judge error could change our headline numbers.

**Tried.**
1. **A third judge.** GPT-5.5 (OpenAI) labeled all 554 texts with the same rubric, prompt, batch size and shuffled batches as the Claude judges (`scripts/label_with_gpt.py`).
2. **A known-answer audit of that judge.** For each request we built texts whose correct label comes from how they were made, so no judge decides it:
   - a faithful paraphrase of the author's text, kept only if every number and name survives (acceptable);
   - that paraphrase with one number or name swapped for another from the same paper (not acceptable);
   - the same-length continuation from a different paper (not acceptable).

   That gave 738 items. The paraphrases came from a different model, GPT-4.1.
3. **Two corrections.**
   - The Rogan and Gladen (1978) formula uses the judge's measured error rates to correct its acceptance rate.
   - A Dawid and Skene (1979) model estimates every judge's error rates from their three-way agreement, with no gold labels at all.
4. **The headline results rerun** on GPT, majority and Dawid-Skene labels.

All rules were fixed before any GPT label was seen. We have no Claude access for the audit, so only GPT was audited directly.

**Observed.**

| | Dev | Test |
|---|---:|---:|
| Agreement, Opus and Sonnet (kappa) | 96% (0.91) | 93% (0.83) |
| Agreement, Opus and GPT (kappa) | 88% (0.74) | 89% (0.75) |
| Agreement, Sonnet and GPT (kappa) | 90% (0.78) | 88% (0.73) |
| All three agree | 86% | 85% |
| Acceptable: Opus / Sonnet / GPT (all texts) | 40% / 38% / 38% | 34% / 30% / 36% |

| Known-answer audit of GPT | Dev | Test |
|---|---:|---:|
| Accepts faithful paraphrases (sensitivity) | 99% (142) | 98% (133) |
| Rejects one swapped number or name (specificity) | 80% (80) [69, 90] | 87% (83) [78, 94] |
| Rejects another paper's text | 100% (150) | 100% (150) |

| Test full suggestions, acceptable | |
|---|---:|
| Opus / Sonnet / GPT, as labeled | 29% / 25% / 33% |
| Dawid-Skene estimate (all three judges) | 29% |
| GPT corrected with its audit error rates | 20% |

| Test full suggestions, by label set | Opus | Sonnet | GPT | Majority |
|---|---:|---:|---:|---:|
| ROUGE-L at least 0.20 but unacceptable | 64% | 67% | 61% | 64% |
| Trained probe, AUROC within length | 0.839 | 0.832 | **0.823** | 0.850 |
| Length + P(True) 7B, same | 0.697 | 0.679 | 0.667 | 0.698 |
| Suggestions the probe shows (32): acceptable | 78% | 72% | 78% | 81% |

This table uses the Opus labels from the cut study, as in PLANNING.md's judge check. They differ from the Objective A labels on a few texts: 29% instead of 27% acceptable.

1. **The other company's judge agrees well.** GPT agrees with each Claude judge 88 to 90% of the time (kappa 0.73 to 0.78). That is lower than the two Claude judges agree with each other (0.83 to 0.91), so the Claude pair does share some taste, but not enough to change any conclusion.
2. **Every main result holds on GPT's labels:**
   - ROUGE-L rewards unacceptable text;
   - AlignScore is the best reference metric and BERTScore and BLEURT are worse than ROUGE-L;
   - the trained probe beats P(True) 7B ([+0.04, +0.29]) and ROUGE-L ([+0.09, +0.36]);
   - the suggestions it shows are acceptable 78% of the time.
3. **This removes the circularity worry about the probe.** It was trained on Opus labels only, yet it does almost as well on GPT's labels (0.82 vs 0.84).
4. **The judge's main weakness is the error we care about.** GPT almost never rejects a faithful paraphrase and never accepts another paper's text. But it lets through 13 to 20% of single swapped numbers or names (27 of 163). In 15 of those 27 its note saw the change and called it a minor edit. A few swaps are arguably harmless (BART to PLM), so part of this is our audit, not the judge. The Dawid-Skene model, which needs no gold labels, also rates GPT the least strict judge: specificity 0.92, against 0.97 for Opus and 0.99 for Sonnet.
5. **The corrected acceptance rate is about 20 to 33%:**
   - 25 to 33% as the three judges label it;
   - 29% from Dawid-Skene;
   - 20% if GPT's audit error rates hold for real suggestions.

   So our "about 27% acceptable" is, if anything, generous.

**What this means.** We report every main result with all three judges, and the true acceptance rate as a range. "AI judge" is now a measured source of error, not just a caveat.

**Limits.**
- No person checked any label.
- Only GPT was audited directly.
- The audit items differ from real suggestions: other-paper texts are easy, while one swapped detail is hard. So the 20% correction treats every judge error as the hardest kind.
- Dawid-Skene assumes the judges err independently, which the two Claude judges probably don't.
- A few swapped words are clumsy, for example "Backbone" replaced by "Existing".

## Extension 9: can the model's own samples show which ordinary words are risky?

**Expected.** The risky-word highlight only sees numbers and names. Words the model rarely repeats when asked again should mark the guesses in an ordinary-word claim. This follows SelfCheckGPT (Manakul et al., 2023) and semantic entropy (Farquhar et al., 2024), but per word.

**Tried.** We used the 8 saved samples per request from the final system, at temperature 0.7. A content word is "unsupported" if it appears in at most 1 of the 8 samples, cut to the shown length plus 5 words, and nowhere in the prefix or passage. The rule was fixed before looking. We ran the same checks as the risky-word rule, on the same 554 texts.

**Observed.**

| | Sample rule | Risky-word rule (Ext. 7) |
|---|---:|---:|
| Texts flagged | 75% | 31% |
| Acceptable, flagged vs not (Opus) | 29% vs 60% | 16% vs 46% |
| Rejected texts caught | 84% | 41% |
| **Acceptable texts flagged (false alarms)** | **59%** | 14% |
| Judge's note names a highlighted word, vs a random word | **24% vs 27%** | 43% vs 21% |
| As a text score, AUROC within length (test, Opus) | 0.60 | |

- **It flags almost everything.** At temperature 0.7 the samples vary in wording even when the model is right, so about a quarter of all content words look unsupported, 3.8 per flagged text.
- **It points at the wrong words.** The judge's explanation names a highlighted word no more often than a random one.
- **A stricter cutoff doesn't fix it.** We also tried flagging only words that appear in none of the 8 samples; this was exploratory, added after seeing the main rule. It still flags 48% of acceptable texts, and the highlighted words are still no better than random (24% vs 26%).

**What this means.** Disagreement between samples at the word level mostly measures wording, not facts. We keep the risky-word rule for the display and drop this one. Comparing meanings instead of words, as semantic entropy does at the sentence level, or training a probe per token, are the next things to try.

**Limits.** One temperature and one sample count; exact word matching.

## Reproduce

```
PY=../cis_5300_project_ms2/.venv-ms2/bin/python
$PY scripts/ms4_metric_scores.py --device mps       # ROUGE-L, BERTScore, BLEURT, key-detail F1 on all labeled texts
$PY scripts/ms4_alignscore.py --device mps          # AlignScore vs author and vs source
OPENAI_API_KEY=... $PY scripts/label_with_gpt.py cuts dev     # and: cuts test, audit dev, audit test
$PY scripts/analyze_ms4_metrics.py                  # Extension 6 -> results/ms4-metrics/metric-analysis.json
$PY scripts/analyze_ms4_display.py                  # Extension 7 -> results/ms4-display/
$PY scripts/analyze_ms4_judges3.py                  # Extension 8 -> results/ms4-judges/
$PY scripts/analyze_ms4_word_uncertainty.py         # Extension 9 -> results/ms4-display/word-uncertainty.json
```

Any environment with `torch`, `transformers`, `bert_score`, `rouge_score` and `matplotlib` works.
- The scoring scripts download BLEURT (revision `00397b09`) and the 4.9 GB AlignScore-large checkpoint on their first run.
- The labeling script needs an OpenAI key in the environment; it never writes the key to disk.
- The analysis scripts run on CPU in under a minute.

## References

- Sellam, Das and Parikh (2020). [BLEURT: Learning Robust Metrics for Text Generation](https://aclanthology.org/2020.acl-main.704/). ACL.
- Zha et al. (2023). [AlignScore: Evaluating Factual Consistency with A Unified Alignment Function](https://aclanthology.org/2023.acl-long.634). ACL.
- Zhang et al. (2020). [BERTScore: Evaluating Text Generation with BERT](https://arxiv.org/abs/1904.09675). ICLR.
- Lin (2004). [ROUGE: A Package for Automatic Evaluation of Summaries](https://aclanthology.org/W04-1013/). ACL Workshop.
- Kadavath et al. (2022). [Language Models (Mostly) Know What They Know](https://arxiv.org/abs/2207.05221). arXiv:2207.05221.
- Zheng et al. (2023). [Judging LLM-as-a-Judge with MT-Bench and Chatbot Arena](https://arxiv.org/abs/2306.05685). NeurIPS Datasets and Benchmarks.
- Rogan and Gladen (1978). Estimating prevalence from the results of a screening test. American Journal of Epidemiology.
- Dawid and Skene (1979). Maximum likelihood estimation of observer error-rates using the EM algorithm. Applied Statistics.
- (2025). [How to Correctly Report LLM-as-a-Judge Evaluations](https://arxiv.org/abs/2511.21140). arXiv:2511.21140.
- Manakul, Liusie and Gales (2023). [SelfCheckGPT: Zero-Resource Black-Box Hallucination Detection](https://arxiv.org/abs/2303.08896). EMNLP.
- Farquhar et al. (2024). [Detecting hallucinations in large language models using semantic entropy](https://www.nature.com/articles/s41586-024-07421-0). Nature.
