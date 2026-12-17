# Day 1 · Should we test personalized homepage picks?

**Decision for the product team.** Choose whether to run an A/B test of 12 personalized recommendations for returning shoppers. The reference experience, B0, shows everyone the same seven-day bestsellers. The homepage scenario is hypothetical. Only a randomized trial could measure incremental purchases.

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

## Decision protocol

**Original assumptions.** Before analysis we required a positive lower bound for the MAP difference, a win in at least two validation weeks, an overall HitRate loss of at most 0.5 percentage points versus B0 and at least 95% of B1 catalog coverage.

**Amendment after seeing validation and before opening Test.** The 31–90 day group lost matches despite an overall gain. We added a per-group limit, the fallback policy H and a minimum lower confidence bound of +1 percentage point for the HitRate difference. These are project assumptions. The validation data informed them, so only the reserved week can provide a fresh check.

1. **Retrieval.** Fix source quotas on the four training weeks starting July 29, August 5, 12 and 19. Keep at most 200 candidates. Use C3 only if its mean Recall@200 gain over B2 is at least 0.01 and it wins at least two of the three validation weeks. L must reorder exactly the selected pool. Compare L with the rule for that pool separately.
2. **Selection.** Average weekly MAP@12 equally over August 26, September 2 and 9. Select B1, B2 or L in that tie order. Check HitRate@12 against B0 overall and within each recency group. Route any group losing more than 0.005 on average to B0. Call the resulting lists H.
3. **Before Test.** Recompute H's overall HitRate, MAP wins and coverage from the mixed lists. Count distinct articles shown in buyers' top 12, divided by all distinct articles in the preceding 90 days. Require mean weekly H coverage to reach 95% of mean weekly B1 coverage and H to meet the overall HitRate floor. If either check fails, continue analysis and leave Test closed. Freeze the selected model, group routing and settings before scoring September 16–22 once.
4. **Test.** Compare H with B0 on the same eligible buyers. Resample buyers with replacement 2,000 times using seed 42. Report the paired mean AP@12 and Hit@12 differences and their 95% percentile intervals. Do not change the policy using the secondary comparisons.

| Decision | Evidence required |
| --- | --- |
| Propose an A/B test | Lower bound for ΔMAP > 0, lower bound for ΔHitRate ≥ 0.01, H beats B0 on MAP in at least 2/3 validation weeks, and no Test group loses more than 0.005 HitRate. |
| Keep B0 | Either upper bound is below zero. |
| Continue analysis | All other outcomes. |

A 0.01 gain corresponds to ten additional buyers with a matching item per 1,000 buyers. It cannot establish how many additional purchases a live recommendation would cause. [Settings](../../config.toml) · [Decision rules](../../src/protocol.py) · [Paired intervals](../../src/metrics.py)
