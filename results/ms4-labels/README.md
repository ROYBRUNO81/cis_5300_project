# Human labels for the final MS4 system

The sheets contain test suggestions from LoRA + BM25 top-1, in random order.

- `rater-a-150.csv`: all 150 test suggestions (Sheila).
- `rater-b-30.csv`: 30 of the same rows, 10 per target length (Bruno), used for agreement.

Fill in three columns. Don't edit the others, and don't compare answers until both sheets are done.

1. `acceptable`: `1` if an author could keep this continuation with at most small wording edits, else `0`.
   It doesn't need to match the author's wording, but it must fit the prefix and must not contradict
   the author's continuation on a fact, number or direction.
2. `error_type`: only when `acceptable` is 0. Choose the main problem:

| Value | Meaning |
|---|---|
| `generic` | Plausible but says nothing specific |
| `off_topic` | Drifts away from what the paragraph is about |
| `invented` | Number, citation, name or result with no support in the prefix or passage |
| `wrong_claim` | Right topic, but wrong direction, condition or comparison |
| `repetition` | Repeats itself or the prefix |
| `copied` | Copies the retrieved passage where it doesn't fit |
| `other` | Explain in `notes` |

3. `notes`: optional. Mark good examples for the report here.

Confidence scores are left out on purpose. These labels will test whether consistency predicts human
acceptability as well as ROUGE-L. `results/ms4-confidence/dev-annotation.csv` is an older sheet for the
frozen model and doesn't need to be filled in.
