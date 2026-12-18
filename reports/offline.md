# Should the homepage personalize its 12 picks?

**Test R2 against shared bestsellers in a randomized experiment.** For every 1,000 eligible buyers in the reserved week, the personalized list matched a purchase for **70.4 more people** than bestsellers did. The paired 95% interval runs from 67.0 to 73.5. Keep bestsellers as the default until a live test measures whether personalization changes purchases.

[Read the decision memo](decision_memo.md) · [Review the experiment design](experiment_design.md)

![R2 gained 206.3 matches per 1,000 buyers last active 1–7 days ago, 48.1 for 8–30 days and 0.6 for 31–90 days.](day-20/paired.png)

## How the comparison works

At each weekly cutoff we used the prior 90 days to identify recent customers and build features. B0 shows everyone the same 12 articles with the most distinct buyers in the previous seven days. Personalization has two stages.

1. **Retrieve 200 candidates.** B2 combines the customer's past purchases, articles bought together on the same day and bestsellers.
2. **Choose 12 articles.** LightGBM LambdaRank (L3) orders the pool. R2 protects up to two less popular articles from the customer's 12 most recent distinct purchases. L3 fills the remaining slots.

We trained on four weeks from July 29 and [compared models](day-14/comparison.md) on three separate weeks from August 26. L3 improved ranking but retained only 63.46% of the catalog coverage of the repeat-purchase baseline B1. The minimum was 95%. After this failure, we explored three protection rules on those same validation weeks. R2 retained 98.37% of B1's coverage and beat B0 on MAP@12 in all three weeks. We [recorded the change](day-19/decision.md) and [locked R2](../frozen-r2.json) before evaluating September 16–22, 2020 once.

## What the reserved week showed

Of 534,006 customers with a purchase in the previous 90 days, 50,517 bought again in the next week. The ranking metrics include all 50,517, even buyers with no matching candidate. HitRate counts buyers with at least one match in the first 12 positions. MAP also rewards ranking purchased items higher.

| Measure | B0 | R2 | R2 minus B0 | Paired 95% interval |
| --- | ---: | ---: | ---: | ---: |
| MAP@12 | 0.009331 | 0.036208 | +0.026877 | +0.025510 to +0.028162 |
| HitRate@12 | 6.59% | 13.63% | +7.04 pp | +6.70 to +7.35 pp |

The lower bounds cleared the required zero MAP gain and one percentage point HitRate gain. No recency group lost more than the permitted 0.5 percentage points of HitRate. The [2,000 paired bootstrap draws](day-19/test.md) capture uncertainty across buyers within this week. They do not address seasonal variation or the effect of showing recommendations.

## What did personalization add?

The size of the gain depends on the starting point. Across the same 50,517 buyers, R2 matched 70.4 more per 1,000 than shared bestsellers. Against a simple rule that puts past purchases first, the difference shrank to 22.7 per 1,000.

| Alternative list | Buyers matched out of 50,517 | Additional buyers matched by R2 per 1,000 |
| --- | ---: | ---: |
| B0 · Shared bestsellers | 3,328 | +70.4 |
| B1 · Past purchases first | 5,737 | +22.7 |
| B2 · Past purchases and co-purchases | 5,923 | +19.1 |
| L3 · Ranking without protected slots | 7,129 | -4.8 |

R2 matched 6,886 buyers. Compared with L3, it gave up 243 matches while expanding the number of distinct products across all lists from 16,096 to 26,174. We chose this trade-off on validation to keep at least 95% of B1's catalog coverage.

Only the B0 comparison has the paired intervals above. The other rows describe [the same saved week](day-19/test.md#what-did-the-ranking-model-contribute) and do not establish how shoppers would respond to a different list.

## Where the decision is fragile

- **Recency matters.** Buyers active in the last 30 days contributed 3,547 of the 3,558 net matches. At 31–90 days, R2 alone matched 627 buyers and B0 alone matched 616. MAP fell by 0.000331 in that group. Monitor it separately in the experiment.
- **Retrieval limits the ranker.** The [30-case review and full breakdown](day-20/analysis.md) show that 29,028 of 43,631 misses contained no purchased item in the candidate pool. Future development should first investigate which relevant products never reach the ranker. Use a new evaluation period for any changed policy.
- **Matching a purchase can mean predicting something the shopper would buy anyway.** If a randomized experiment shows a lower seven-day purchase rate under R2 across all assigned customers, keep B0. The offline gain alone cannot establish incremental orders or revenue.

## Verify the evidence

The [validation audit](day-18/audit.md) checks time boundaries and denominators. The [saved Test metrics](day-19/metrics.json) and [error counts](day-20/errors.json) support the table and chart. Run `python -m src.holdout_report` and `python -m src.error_report` to verify the aggregates without reopening Test.
