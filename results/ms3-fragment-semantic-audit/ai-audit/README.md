# Scientific claim audit on development papers

One AI reviewer assessed all 120 continuations from 30 papers. The main comparison excludes the six previously inspected pilot papers. Three further spans contained only a citation and an unfinished pointer to statistics, acknowledgments, or an unfinished list of comparator methods. This leaves 21 papers with scorable content. All 30 remain in the CSVs.

| System | Mean fraction of reference units preserved | Papers with a contradicted unit |
| --- | ---: | ---: |
| Prefix only | 13.9% | 2/21 |
| BM25 paragraph | 25.0% | 1/21 |
| Dense paragraph | 24.2% | 2/21 |
| Dense fragment | 21.0% | 2/21 |

Count a paraphrase when it conveys the specified unit in conjunction with the prefix. A topic match alone earns no credit. A different number, reversed mapping or explicit denial counts as a contradiction when it conflicts with the specified unit. Silence counts as omission. Average the fraction of preserved units within each paper, then weight papers equally. Short references sometimes merely complete a definition or name the scope of a study. These units are easier to recover than a new numerical finding.

BM25 gained 11.1 percentage points over prefix only (paired paper bootstrap 95% interval 2.4 to 20.6). Its 4.0 point advantage over fragments was uncertain (−4.8 to 12.7). These intervals reflect variation across the sampled papers. The systems were explored on this dev set and one reviewer supplied all judgments. There is no independent human rating. Candidate letters hid system identity during comparison, although identical outputs, earlier pilots and recognizable retrieved wording can reveal clues.

## What the passages actually contained

Among the 21 scorable nonpilot papers, six selected fragments supplied evidence for at least one reference unit. Across these fragments, six units had evidence and four appeared in the output. Six BM25 paragraphs supplied evidence for eight units, of which four appeared in the output. Availability here means the reconstructed excerpt supports the content of the unit. The rest of the paper may contain further evidence. Only BM25 and fragment passages have reconstructed excerpts in this audit.

* **Specificity lost during retrieval.** For speech translation (2212.03657:1), both passages mentioned mixing at three levels. BM25 named word, sentence and frame levels, and Qwen reproduced all three. The fragment omitted the names and Qwen described external translation data instead. Neither excerpt explained noun replacement.
* **Available evidence unused.** For egocentric video reasoning (2511.18242:2), the fragment described checking an anticipated plan against the video. The generated continuation did not say that later observations can verify the outcome. For closed book QA (2412.14964:2), both excerpts explicitly mentioned closed book evaluation, yet both outputs moved to a model name.
* **Numerical finding missing from both passages.** For material classification (2507.05184:4), neither excerpt supplied the gold accuracy change from 73.5% to 79.7%. Every system supplied a different pair of numbers. Recovering the direction of improvement from the prefix did not recover its magnitude.

These examples distinguish missing evidence from unused evidence. The experiment changes both the candidate passages and the retrieval unit, so it cannot isolate a causal effect of cutting sentences from the same paragraph.

## Files and scope

01 lists the gold units. 02 records each candidate's preserved, omitted and contradicted unit IDs plus qualitative notes on additional content. 03 maps letters to systems. 04 records unit evidence and missed evidence in each reconstructed excerpt. The two JSON summaries give the nonpilot comparison and the sensitivity comparison including pilots. Added claims were checked against the supplied reference and selectively discussed against retrieved evidence. A paper-wide verification of every extra statement was outside this audit, so these data do not establish a hallucination rate.
