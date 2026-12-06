# Retrieval hypothesis audit

We revisited the 27 reference claims that the previous AI audit marked as both absent from BM25 top-1 context and omitted by Qwen. They span 17 development papers after the earlier pilot exclusions. A single AI reviewer judged 81 claim–candidate pairs across 51 distinct paragraphs. Complete support requires the claim's specific relation and qualifiers. Related topic, partial orderings and generic verification receive partial support.

| Question | Observed count |
| --- | ---: |
| Missing claims fully supported in full BM25 top-3 paragraphs | 1/27 |
| Missing claims fully supported in those paragraphs after a 256-token head cap | 1/27 |
| Claims with support in the shortlist lost to the head cap | 0/27 |
| Missing claims supported by original BM25 top-1 context | 0/27 |
| Missing claims supported after fixed sentence selection | 0/27 |

The one recoverable claim is simulation of interactions in an unseen environment (2505.05495:1). Rank 3 explicitly describes simulating future observations and simulating seen and unseen parts of the world. Its 216-token abstract already fits the budget. The fixed sentence selector chose rank 1 instead. We judged the abstract sufficient for this broad simulation unit. A stricter requirement for explicit repeated trajectory rollout could reduce this count.

The video reasoning case (2511.18242:2) has plan verification in ranks 2 and 3, but neither explicitly says that subsequent observations validate the outcome. We therefore marked these partial. The earlier oracle generation used a sentence from rank 4, outside this shortlist. These results refine the earlier statement that rank 3 supplied the required evidence.

For multilingual retrieval (2502.11175:2), rank 3 says high-resource languages are preferred. It omits the complete high > mid > low ordering and the proposed pretraining explanation. For speech augmentation, the shortlisted abstract names word/sentence/frame mixing but omits noun replacement. These are evidence specificity failures.

## Fixed selection rule

Compute BM25 sentence scores against the prefix across the top three paragraphs, using k1=1.2 and b=0.75. Choose the highest scoring sentence, breaking ties by paragraph rank and sentence offset. Include its previous sentence and then its next sentence when each expansion fits 256 Qwen tokens. Truncate an oversized center sentence to 256 tokens. This rule uses the prefix only. It was chosen for this exploratory comparison and has not been validated independently.

The saved tokenizer is the tokenizer.json from Qwen/Qwen2.5-1.5B revision 8faed761d45a263340a0528343f099c05c9a4323. Script checks include the 2048-token input allowance for paragraph heads. The source data contain only eligible earlier paragraphs. No new generator inference was performed.

The selection comparison measures complete support for the 27 previously missing claims. It does not establish whether the selector preserves the claims that BM25 already supplied. Zero recovery on this subset supplies no evidence to adopt this rule.

## Reproduce and inspect

Run from the project root:

```bash
python3 scripts/audit_ms3_shortlist.py
```

The script reconstructs candidates and fixed selections. Claim judgments are recorded manually in claim-shortlist-ratings.csv. candidate-excerpts.json stores full paragraphs and tokenizer-capped heads. sentence-selection.json records selected text and source offsets. summary.json contains the counts.

This audit covers BM25 top 3. Dense top 3 was not reconstructed. Results apply to this selected development failure subset, with one AI judge and no independent human agreement measurement. Zero observed truncation loss applies to complete support within these candidates. It does not establish that truncation is harmless across the dataset.

The evidence supports investigating candidate coverage beyond this shortlist before another selector or generation run. It also shows why broad topical relevance can coexist with low scientific claim recall.

## Expanded search across all eligible earlier paragraphs

We screened 475 earlier extracted paragraphs across the same 17 development papers for support of the 27 missing claims. We used claim-specific terms and variants to locate candidate sentences and inspected their source context, including the earlier shortlist. The saved all-earlier-candidates.json contains every paragraph and its reconstructed BM25 rank. Negative findings mean no complete support was found by this AI review. They do not prove semantic absence under all paraphrases.

| BM25 depth | Missing claims with complete support found |
| --- | ---: |
| Top 1 | 0/27 |
| Top 3 | 1/27 |
| Top 5 | 3/27 |
| Top 10 | 3/27 |
| All eligible earlier paragraphs | 3/27 |

Two newly recovered units first appear at rank 4. The video paper describes grounding anticipated actions in subsequent visual observations. The material paper explains transforming target images xt into source images xs, corroborated by the more explicit Source Transform paragraph at rank 34. The video abstract is 262 tokens long, but its complete supporting clause occurs before the 256-token cutoff. All recorded support quotes survive the head cap.

The simulation unit from the original shortlist remains counted using the same broad interpretation. For video verification, grounding and verification are taken together as support for the reference relation. These entailment judgments admit reviewer disagreement. The video oracle generation already failed to preserve this unit, despite explicit supporting evidence.

The remaining 24 units include exact experimental numbers, new augmentation steps, formal definitions and interpretations first introduced around the target position. We found related topics without the complete claim in many cases. This assessment concerns the extracted earlier text. It does not cover omitted equations, tables, figures, later paper sections, or external sources. It also does not measure dense retrieval's ranking, though any dense retrieval restricted to these same paragraphs shares this evidence pool.

Increasing the candidate shortlist to five adds two recoverable units in this failure subset. These counts are oracle coverage ceilings for this review, not generated claim recall. They justify a small selector diagnostic, while the observed coverage ceiling provides little reason for a large generation sweep. The fixed sentence selector previously tested was restricted to top 3; it has not been evaluated over top 5 here.

expanded-claim-ratings.csv lists all 27 decisions. expanded-evidence.csv records every positive source quote, rank and token-cap check. expanded-summary.json stores the depth counts.
