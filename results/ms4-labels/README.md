> **Update, December 14:** the two rater sheets were not filled in. We use AI labels only, from Claude Opus 5.5, checked by a second judge, Claude Sonnet 5.5
> (`results/ms4-cuts/judge-check.json`). The rubric below is the one both judges used.

# Labels for the final MS4 system

The sheets contain suggestions from LoRA + BM25 top-1.

- `rater-a-30.csv` (Sheila) and `rater-b-30.csv` (Bruno): the same 30 test suggestions, 10 per target length.
- `ai-dev-150.csv` and `ai-test-150.csv`: every dev and test suggestion, labeled by Claude.
- `ai-*-sufficiency.csv`: whether the prefix and passage contain what the author wrote next, labeled by Claude.
- `ai-repeat-30.csv`: a second Claude pass on the shared 30, to check that it is consistent.

**Raters: please don't open the `ai-` files until you finish.** Budget about 45 minutes.

People label 30 and the AI judge labels all 300. We use the AI labels for calibration only if they agree with
people well enough on the shared 30 (see [PLANNING.md](../../PLANNING.md)).

Fill in three columns. Don't edit the others, and don't compare answers, or look at the AI labels, until both sheets are done.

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
