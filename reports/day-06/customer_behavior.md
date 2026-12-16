# How much should recommendations rely on purchase history?

**Include products outside each shopper’s recent purchase history.** Even among shoppers who had bought something in the past seven days, a list limited to their previous 90 days of purchases would have missed **90.32%** of the items they bought in the two training weeks. We count each article once per shopper per week.

[Open the executed notebook](../../notebooks/01_customer_behavior.ipynb) · [Inspect the aggregate counts and intervals](behavior_summary.json)

## 1. Who buys again?

![Seven-day purchase rates over the training weeks were 18.67%, 11.57% and 6.88% across the three recency groups.](purchase_rate.png)

Between August 12 and 25, 2020, shoppers whose last purchase was 1–7 days earlier bought again at **2.72 times** the rate of those whose last purchase was 31–90 days earlier. This difference could reflect their usual shopping frequency. It gives us a reason to report results by recency when comparing the shared bestseller list (B0) with personalized picks.

Each denominator counts eligible customer–weeks, including weeks when the shopper bought nothing. The numbers under each group show buyer–weeks divided by eligible customer–weeks.

### Uncertainty

We resampled 561,954 customers with replacement 2,000 times using a Tesla T4 and seed 42. Both weeks for a returning customer stayed together, even when the customer changed groups. For each draw, we recomputed each group's rate and the difference between the most and least recent groups. The middle 95% of those differences ran from **11.58 to 12.01 percentage points**.

The interval reflects variation across customers for these two weeks. It does not account for seasonal change or establish how many purchases a different recommendation would cause.

## 2. Do shoppers buy the same article?

![Weekly repeat share by recency, with the two training weeks separated from the three validation weeks. Across all groups repeat share ranged from 3.10% to 4.02%.](repeat_share.png)

Each distinct customer–article pair counts once per week. A repeat requires a purchase of the same article by that shopper in the preceding 90 days. The two training weeks contained **13,551 repeats among 355,730 pairs (3.81%)**. Even the 1–7 day group had only 8,626 repeats among 89,106 pairs (9.68%).

The three validation weeks show the same group ordering. We use these weeks to check whether the pattern persists. No transactions from the reserved September 16–22 week entered either chart.

**Recommendation experiment.** Compare B1 (recent purchases plus popular items) with B0 by recency. Then check whether B2 (adding items often bought together) retrieves more of the missed purchases at the same 200-item limit. Keep overall MAP@12 as the primary ranking metric. A repeat share alone cannot tell us which model will rank better.

## Reproduction

The [public notebook](../../notebooks/01_customer_behavior.ipynb) reads the 15 sets of [Day 5 counts](../day-05/segments.md) and the aggregate bootstrap results. The [private computation](../../src/day06.py) used only training rows from Day 4 for the bootstrap. Its totals matched the two training weeks in Day 5. See the [run instructions](../../README.md#reproduce-day-6).
