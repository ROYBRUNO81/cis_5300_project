# Labels for the final MS4 system

Every label here comes from an AI judge. **No person labeled these suggestions.** The suggestions come from LoRA + BM25 top-1.

- `ai-dev-150.csv` and `ai-test-150.csv`: every dev and test suggestion, labeled by Claude Opus 5.5 (`scripts/label_with_claude.py`).
- `ai-*-sufficiency.csv`: whether the prefix and passage contain what the author wrote next, labeled by Claude Opus 5.5.
- `ai-repeat-30.csv`: Claude Opus 5.5 labeling 30 test suggestions a second time, to check that it is consistent (29 of 30 match).
- A second judge, Claude Sonnet 5.5, labeled all suggestions and their 10- and 30-word cuts: see `results/ms4-cuts/` and
  `scripts/check_ms4_judges.py`. The two judges agree on 96% of dev and 93% of test labels.

Each batch is a fresh call that sees only the text, never a confidence score, ROUGE-L or which system wrote it.

## Rubric used by both judges

Each label has three parts:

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

3. `notes`: a short reason.

`results/ms4-confidence/dev-annotation.csv` is an older sheet for the frozen model and isn't used.
