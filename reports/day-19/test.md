# Day 19 · Should the team test R2 on the homepage?

**Propose a randomized A/B test of R2 against shared bestsellers.** In the reserved week, R2 matched at least one purchase for 6,886 of 50,517 eligible buyers. Bestsellers matched 3,328. The net gain was **70.4 more buyers with a match per 1,000**. Almost all of that gain came from shoppers active in the previous 30 days.

![The 95% intervals for MAP and matches per 1,000 clear their pre-Test decision thresholds.](holdout.png)

## Primary comparison

On September 16–22, 2020, the same buyers received offline scores for both lists. H denotes R2 in the [saved Test aggregates](metrics.json). The [R2 amendment](../../frozen-r2.json) was [committed before the single Test evaluation](https://github.com/TruongTrikhai/RecommendedSystem/commit/f6f390ed27f7271d91cab409d58a82dd9547da08).

| Measure | B0 | H · R2 | R2 minus B0 | Paired 95% interval |
| --- | ---: | ---: | ---: | ---: |
| MAP@12 | 0.009331 | 0.036208 | +0.026877 | [+0.025510, +0.028162] |
| HitRate@12 | 6.59% | 13.63% | +7.04 pp | [+6.70, +7.35] pp |

We paired AP@12 and Hit@12 by buyer, then resampled the 50,517 buyers with replacement 2,000 times using seed 42 and shared draws across metrics. The percentile intervals describe sampling variation within this week. They cannot quantify how results will change in another season or how shoppers will react to a live recommendation.

### Did the comparison meet the decision criteria?

- The lower MAP bound was positive. The lower HitRate bound was +6.70 percentage points, above the required +1 point.
- R2 beat B0 on MAP in all three validation weeks. It retained 98.37% of B1's coverage against the required 95%.
- All three Test groups cleared the maximum HitRate loss of 0.5 percentage points. The oldest group gained only **11 net hits** among 18,431 buyers, and its MAP fell slightly. Monitor this group explicitly in the experiment.

| Last purchase | Buyers | B0 HitRate | R2 HitRate | Change in pp | Change in MAP | Net hits |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| 1–7 days | 12,670 | 6.09% | 26.72% | +20.63 | +0.084531 | +2,614 |
| 8–30 days | 19,416 | 6.65% | 11.46% | +4.81 | +0.015082 | +933 |
| 31–90 days | 18,431 | 6.86% | 6.92% | +0.06 | −0.000331 | +11 |

## What did the ranking model contribute?

| Method | MAP@12 | HitRate@12 | Recall@200 | Catalog coverage | Repeat share |
| --- | ---: | ---: | ---: | ---: | ---: |
| B0 · Bestsellers | 0.009331 | 6.59% | 18.24% | 0.03% | 0.54% |
| B1 · Past purchases | 0.031925 | 11.36% | 21.79% | 62.75% | 61.04% |
| B2 · Co-purchases | 0.032767 | 11.72% | 23.31% | 63.19% | 61.04% |
| L · L3 without slot protection | 0.036424 | 14.11% | 23.31% | 37.87% | 26.39% |
| H · R2 | 0.036208 | 13.63% | 23.31% | 61.58% | 34.88% |

L3 gained 0.003657 MAP and 2.39 percentage points of HitRate over B2 on identical candidates. R2 gave up 243 hits relative to L3 while increasing catalog coverage from 37.87% to 61.58%. R2 showed 26,174 of 42,505 historical articles, retaining 98.13% of B1's coverage on Test. We kept the [pre-Test selection](decision.md) despite L3's higher accuracy.

## Scope and reproducibility

History covered June 18 through September 15. Of 534,006 eligible shoppers, 9.46% bought during the following week. The ranking comparison includes every eligible buyer, including those with zero matches. Of 68,984 weekly buyers, 18,467 (26.77%) lacked recent history and were outside the comparison.

The original L3 policy failed the validation coverage check. R2 was chosen after exploring three slot budgets on the same validation weeks. The original weights, dates, sample definition, thresholds and bootstrap settings stayed fixed. The [first gate](original_gate.json) documents that earlier decision. Only the amended policy governed the reserved comparison.

The private Kaggle run took 161.82 seconds. LightGBM predicted on CPU. A Tesla T4 sorted scores and independently verified 252,585 buyer–method score sets. Private Parquet files retain buyer scores and review lists for error analysis. Run `python -m src.holdout_report` to [check the aggregates](../../src/holdout_report.py) without reading Test again.

Purchase matches are descriptive. The dataset contains no randomized homepage exposure. A live A/B test would be needed to measure incremental orders or revenue.
