# Day 1 · Should we test personalized homepage picks?

**Decision for the product team.** Choose whether to run an A/B test of 12 personalized recommendations for returning shoppers. The reference experience, B0, shows everyone the same seven-day bestsellers. This is a study design. We have no measured H&M results yet.

## Hypothesis and population

Purchase history should help rank a shopper's next purchases earlier than popularity alone. We expect repeat purchases to help most for people who bought recently. Explore three groups based on days since last purchase (1–7, 8–30, 31–90). Keep the overall comparison primary.

At the start of each prediction week, include shoppers who purchased in the previous 90 days. Compute the seven-day purchase rate over all eligible shoppers. Evaluate ranking among those who buy during the next seven days, including buyers for whom the list misses every item. Report the share of buyers outside the target population separately.

## Worked example

Five fictional shoppers qualify. Only A, B and C buy that week, giving an observed purchase rate of 3/5. The table shows the positions of purchased items within each top 12. Repeated purchases of the same product count once.

| Buyer | Purchased IDs | B0 hit positions | Personalized hit positions | B0 AP@12 | Personalized AP@12 |
| --- | --- | --- | --- | ---: | ---: |
| A | 02, 02, 13 | 2 | 1, 3 | (1/2)/2 = 1/4 | (1 + 2/3)/2 = 5/6 |
| B | 04 | 4 | 2 | 1/4 | 1/2 |
| C | 99 | None | None | 0 | 0 |
| **Mean** | | | | **1/6** | **4/9** |

**MAP@12** averages each buyer's AP@12. Add precision at every correct position, then divide by the smaller of 12 and the number of distinct purchased products. A's missed product still counts in the denominator. Both lists have **HitRate@12 of 2/3** because both reach buyers A and B. Better ranks and an additional correct item for A raise MAP@12 by 5/18.

## Decision rule set before analysis

Choose B1, B2 or L by mean weekly validation MAP@12. Break ties in that order. On the reserved week, subtract each buyer's B0 AP@12 from their challenger score. Resample those paired differences 2,000 times and take the 2.5th and 97.5th percentiles of the bootstrap means.

| Propose an A/B test only if all conditions pass | Reason |
| --- | --- |
| The 95% interval lies above zero and the challenger beats B0 in at least two of three validation weeks. | Check buyer uncertainty and week-to-week consistency separately. |
| HitRate@12 drops by at most 0.5 percentage points versus B0. | Allow at most five fewer buyers with a matching item per 1,000 buyers. |
| Catalog coverage retains at least 95% of B1 coverage. | B0 shows only 12 unique items. B1 provides a more informative reference for assortment breadth. |

Coverage is the share of distinct products in the 90-day history shown at least once across the same scored buyers' top 12. The thresholds are **project assumptions**, independent of any retailer policy. Keep B0 if the entire interval is below zero. Investigate all other inconclusive results or trade-offs. Only a randomized experiment can establish incremental impact on purchases.
