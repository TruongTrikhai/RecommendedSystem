# Would personalized homepage picks bring more customers back to buy?

**Proposed A/B experiment · No live traffic or conversion results.** Compare the frozen R2 policy with shared bestsellers. The decision is whether to expand R2 to returning customers who open the homepage.

The [offline analysis](offline.md) found 70.4 more matches per 1,000 **buyers**. A match may simply predict a purchase someone would make anyway. The experiment asks how many more **assigned customers** buy within seven days when the homepage offers R2.

## Who enters and what changes?

At the first signed-in homepage open during recruitment, look back exactly 90 days for a paid order linked to the account. Record this decision once. Customers without qualifying history stay on the current experience outside the experiment.

Before requesting the list, the assignment service draws A or B with equal probability per eligible customer. Persist the draw atomically under the experiment and account keys. Reuse it across devices and visits, including the last enrollee's entire follow-up. Close recruitment at the predeclared target without looking at purchase rates.

| Arm | Policy | What the customer receives |
| --- | --- | --- |
| A | B0 | The 12 bestsellers ranked by distinct buyers over the previous seven days |
| B | [R2](../frozen-r2.json) | B2 retrieves 200 candidates. L3 orders them and R2 protects up to two less popular past purchases in the top 12. |

Keep placement, layout, 12 slots, inventory rules and refresh schedule identical. Pin both policy versions. An error or timeout stays attributed to the original arm. Record the failure even if the page subsequently recovers.

## Count each customer once

| Population | Membership | Use |
| --- | --- | --- |
| Eligible | First signed-in open with a paid order in the preceding 90 days | Reconcile admissions against the assignment log |
| Assigned | A persisted A or B decision before the first list request | **Primary denominator** in each arm |
| Exposed | At least one recorded list impression during follow-up | Check delivery and visibility |
| Buyer | At least one paid order during follow-up, regardless of exposure, click or product | **Primary numerator** in each arm |

A buyer can miss the list entirely. Use impressions and clicks for diagnostics. Restricting the primary analysis to viewers or clickers can bias the comparison because assignment can affect both behaviors.

**Primary outcome** — For each arm, divide unique buyers by all assigned customers. Count any linked paid order from assignment inclusive to 168 hours later exclusive. Multiple orders count once. Keep non-clickers, failed loads and customers with no purchase. This estimates the intention-to-treat effect of assigning R2.

## When to read the result

1. **Before enrollment**, measure the current purchase rate and daily eligible traffic on this same homepage population. Lock sample size, eligibility, policies, analysis and decision limits. The [historical buyer comparison](day-19/test.md) cannot supply the homepage conversion baseline.
2. **During enrollment**, monitor logging, assignment balance and service health. Check the 50/50 split on unique assignments using a Pearson sample ratio check. Investigate a p-value below 0.001, missing assignments, duplicate keys, arm switches or missing events before interpreting outcomes. Never drop affected customers to fix the split.
3. **After enrollment**, wait for the last person's full 168 hours and confirm that all event feeds are complete. Read the primary comparison once. Report both counts and rates, the absolute difference B minus A in percentage points and the difference per 1,000 assigned customers.

Test equal purchase rates against a two-sided alternative with a pooled two-proportion z-test at 5% significance. Use the two separate arm variances for a 95% confidence interval on the absolute difference. A positive estimate with an interval spanning zero remains inconclusive.

## What would justify rollout?

These are **illustrative planning limits**. Product and engineering would need to confirm them against economics and service performance before a live test.

| Measure | Proposed rule |
| --- | --- |
| Seven-day purchase rate | Require a positive result at the 5% level, a 95% interval above zero and an estimated gain of at least 0.50 percentage points (5 buyers per 1,000 assigned). |
| First list request failure rate | The share of assigned customers whose first request errors or times out may rise by at most 0.10 percentage points. |
| First list request latency | The 95th percentile across all first requests, including failures and timeouts, may increase by at most 100 ms. |

Consider expansion only if the data checks and all three rules pass. Otherwise keep B0 and investigate. A minimum useful point estimate is a business assumption. The minimum detectable effect used for power planning answers a separate question.

Report the three pre-assignment recency groups as exploratory checks. In the [31–90 day group](day-20/analysis.md), offline R2 gained 627 matches and lost 616. Inspect this group for harm without choosing a new winner from subgroup results.

## Why the denominator matters

**Synthetic example only.** Ten fictional accounts open the homepage. Eight qualify and receive assignments. One B buyer encounters a load error. The other B buyer never scrolls far enough to see the loaded list.

| Arm | Assigned | Exposed | Clicked | Buyers | Purchase rate among assigned | Purchase rate among exposed |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| A | 4 | 4 | 2 | 2 | 2/4 = 50% | 2/4 = 50% |
| B | 4 | 2 | 1 | 2 | 2/4 = 50% | 0/2 = 0% |

Both arms have the same purchase rate. Restricting the analysis to viewers creates an apparent 50 percentage point disadvantage for B. These eight assignments illustrate the calculation only.

See the [event specification](day-21/events.md), [DuckDB query](../sql/09_experiment_cohort.sql) and [synthetic tests](../tests/test_day21.py). Run `python -m src.day21` from the repository root to reproduce the counts.
