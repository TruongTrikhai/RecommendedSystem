# Homepage picks for returning shoppers

**Run a 50/50 A/B test of 12 personalized picks (R2) against shared bestsellers (B0) for signed-in customers who bought in the past 90 days.** Keep bestsellers as the default while we measure the effect on purchases.

## Why test personalization?

R2 uses each shopper's history and keeps up to two less popular items they bought before. It beat B0 on ranking quality in all three weeks used to select the approach.

We held back September 16-22, 2020 for a final comparison. Of 534,006 eligible H&M customers, 50,517 bought again that week. A match means the buyer purchased at least one of the 12 picks. **R2 matched 70.4 more buyers per 1,000 than B0.**

| Historical comparison | B0 | R2 | Gain | Paired 95% interval |
| --- | ---: | ---: | ---: | ---: |
| Buyers with a match | 6.59% | 13.63% | +7.04 pp | +6.70 to +7.35 pp |
| Ranking quality (MAP@12) | 0.00933 | 0.03621 | +0.02688 | +0.02551 to +0.02816 |

MAP@12 rewards matches near the top. Intervals reflect uncertainty across buyers within one week. Rate differences use percentage points (pp).

## Where the evidence is weakest

Among 18,431 buyers who last shopped 31-90 days earlier, R2 gained 627 matches and lost 616. That leaves just **11 of the 3,558 net additional matches** in this group. Monitor it separately.

One week may miss seasonal shifts. The data record purchases but no homepage views. R2 may simply predict what shoppers would buy anyway.

## How to measure the impact

**Before launch**, confirm the baseline purchase rate and daily eligible traffic. Randomize by account at the first signed-in homepage visit and keep assignments fixed. Log eligibility, assignment, policy version, impressions, clicks, load failures, latency and payments.

**Measure the seven-day purchase rate** across all assigned customers, including those who never see the list. Count each customer once and wait seven days after the final assignment.

**Allow about 39 days** for 31,234 customers per arm and full follow-up, assuming a 5% baseline and 2,000 new assignments per day. In 2,000 simulations with a true 0.50 pp gain, 80.10% detected a difference and 48.95% met the proposed purchase rule.

## When to expand

Require at least **5 additional buyers per 1,000 assigned customers**, a significant two-sided result at 5% and a 95% confidence interval above zero. For each customer's first list request, limit the increase in failures to 0.10 pp and the increase in 95th-percentile latency to 100 ms. **Keep B0 if any check fails.**

[Dashboard](../output/pdf/homepage-dashboard.pdf) · [Offline evidence](offline.md) · [A/B design and simulation](experiment_design.md) · [Event specification](day-21/events.md)
