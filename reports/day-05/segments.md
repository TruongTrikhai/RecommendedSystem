# Day 5 · How does purchase behavior vary with recency?

The seven-day purchase rate was **18.98%** among shoppers who last bought 1–7 days earlier and **7.26%** among those who last bought 31–90 days earlier. The most recent group had the highest rate in all seven development weeks.

The most recent group accounted for **14.22% of eligible customer–weeks** (537,430 of 3,780,485) and **63.66% of repeat item labels** (29,281 of 45,996). Even in that group, only 8.89% of purchased item labels matched a prior article. Keep a source of previously unseen products in the candidate set for all three groups.

## Seven weeks pooled

| Days since purchase | Eligible customer–weeks | Buyer–weeks | Purchase rate | Item labels | Repeats | Repeat share |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| 1–7 | 537,430 | 102,030 | 18.98% | 329,299 | 29,281 | 8.89% |
| 8–30 | 1,237,236 | 147,975 | 11.96% | 480,689 | 12,047 | 2.51% |
| 31–90 | 2,005,819 | 145,528 | 7.26% | 485,151 | 4,668 | 0.96% |

The groups use the last purchase **before** each prediction date. One person can appear in a different group the next week. A rate change can therefore reflect a change in who qualifies. It does not measure a causal effect of showing recommendations.

**What to test next.** In the four training weeks alone, repeat share was 8.56% in the 1–7 day group and 1.09% in the 31–90 day group. Compare the repeat-purchase rule (B1) with popularity (B0) by recency to see whether B1 helps recent shoppers more. Keep overall MAP@12 as the primary metric.

## Weekly purchase rates

Divide buyers by eligible shoppers in the same group and week. The change columns show differences from the previous week within that group. Rates change in percentage points (pp). All changes use unrounded rates, and a dash means there is no comparison.

| Week starting | Days | Eligible | Change in eligible | Buyers | Purchase rate | Change (pp) |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| 2020-07-29 | 1–7 | 80,591 | — | 16,331 | 20.26% | — |
| 2020-07-29 | 8–30 | 183,022 | — | 23,528 | 12.86% | — |
| 2020-07-29 | 31–90 | 272,679 | — | 21,618 | 7.93% | — |
| 2020-08-05 | 1–7 | 82,802 | +2,211 | 15,685 | 18.94% | -1.32 |
| 2020-08-05 | 8–30 | 175,459 | -7,563 | 20,167 | 11.49% | -1.36 |
| 2020-08-05 | 31–90 | 284,337 | +11,658 | 20,083 | 7.06% | -0.86 |
| 2020-08-12 | 1–7 | 74,833 | -7,969 | 14,116 | 18.86% | -0.08 |
| 2020-08-12 | 8–30 | 181,920 | +6,461 | 20,854 | 11.46% | -0.03 |
| 2020-08-12 | 31–90 | 288,637 | +4,300 | 19,560 | 6.78% | -0.29 |
| 2020-08-19 | 1–7 | 71,094 | -3,739 | 13,128 | 18.47% | -0.40 |
| 2020-08-19 | 8–30 | 181,480 | -440 | 21,190 | 11.68% | +0.21 |
| 2020-08-19 | 31–90 | 290,736 | +2,099 | 20,277 | 6.97% | +0.20 |
| 2020-08-26 | 1–7 | 72,035 | +941 | 14,096 | 19.57% | +1.10 |
| 2020-08-26 | 8–30 | 175,756 | -5,724 | 22,417 | 12.75% | +1.08 |
| 2020-08-26 | 31–90 | 290,305 | -431 | 23,067 | 7.95% | +0.97 |
| 2020-09-02 | 1–7 | 80,253 | +8,218 | 14,716 | 18.34% | -1.23 |
| 2020-09-02 | 8–30 | 168,974 | -6,782 | 20,266 | 11.99% | -0.76 |
| 2020-09-02 | 31–90 | 288,016 | -2,289 | 21,050 | 7.31% | -0.64 |
| 2020-09-09 | 1–7 | 75,822 | -4,431 | 13,958 | 18.41% | +0.07 |
| 2020-09-09 | 8–30 | 170,625 | +1,651 | 19,553 | 11.46% | -0.53 |
| 2020-09-09 | 31–90 | 291,109 | +3,093 | 19,873 | 6.83% | -0.48 |

For example, the 1–7 day group grew by 8,218 shoppers on September 2. The group had 620 more buyers, yet its purchase rate fell 1.23 percentage points because the eligible population grew faster.

## Weekly repeat purchases

An item label is a distinct customer–article pair within one week. A repeat requires the same customer to have bought that exact article in the prior 90 days. Divide the total repeats by the total item labels. The pooled rates above use summed counts so a small week cannot receive the same weight as a large one.

| Week starting | Days | Item labels | Repeats | Repeat share | Change (pp) |
| --- | ---: | ---: | ---: | ---: | ---: |
| 2020-07-29 | 1–7 | 56,850 | 4,138 | 7.28% | — |
| 2020-07-29 | 8–30 | 80,636 | 2,109 | 2.62% | — |
| 2020-07-29 | 31–90 | 75,297 | 890 | 1.18% | — |
| 2020-08-05 | 1–7 | 52,943 | 4,269 | 8.06% | +0.78 |
| 2020-08-05 | 8–30 | 68,706 | 1,784 | 2.60% | -0.02 |
| 2020-08-05 | 31–90 | 70,598 | 816 | 1.16% | -0.03 |
| 2020-08-12 | 1–7 | 47,396 | 4,753 | 10.03% | +1.96 |
| 2020-08-12 | 8–30 | 67,949 | 1,875 | 2.76% | +0.16 |
| 2020-08-12 | 31–90 | 66,098 | 671 | 1.02% | -0.14 |
| 2020-08-19 | 1–7 | 41,710 | 3,873 | 9.29% | -0.74 |
| 2020-08-19 | 8–30 | 66,646 | 1,728 | 2.59% | -0.17 |
| 2020-08-19 | 31–90 | 65,931 | 651 | 0.99% | -0.03 |
| 2020-08-26 | 1–7 | 43,552 | 3,742 | 8.59% | -0.69 |
| 2020-08-26 | 8–30 | 71,033 | 1,547 | 2.18% | -0.41 |
| 2020-08-26 | 31–90 | 74,760 | 589 | 0.79% | -0.20 |
| 2020-09-02 | 1–7 | 44,321 | 4,196 | 9.47% | +0.88 |
| 2020-09-02 | 8–30 | 64,470 | 1,451 | 2.25% | +0.07 |
| 2020-09-02 | 31–90 | 67,537 | 515 | 0.76% | -0.03 |
| 2020-09-09 | 1–7 | 42,527 | 4,310 | 10.13% | +0.67 |
| 2020-09-09 | 8–30 | 61,249 | 1,553 | 2.54% | +0.28 |
| 2020-09-09 | 31–90 | 64,930 | 536 | 0.83% | +0.06 |

## Verification

- The [DuckDB query](../../sql/03_segments.sql) uses common table expressions and window functions. It preserves all three groups for each week, including empty groups, and leaves rates undefined when their denominator is zero.
- All 21 rows reconcile with the [Day 4 counts](../day-04/weekly_outcomes.md) for eligible shoppers, buyers, non-buyers, all item labels, repeat labels and new labels. The four training weeks and three validation weeks cover 3,780,485 customer–weeks and 1,295,139 item labels. The reserved week was excluded.
- On Kaggle, [PyTorch on a Tesla T4](../../src/gpu_segments.py) calculated days since purchase from the dates, assigned groups and summed six counts independently of the SQL. The counts matched for all groups. The [reproduction instructions](../reproduction.md#reproduce-day-5-on-kaggle) generate a Parquet table and a JSON audit containing aggregates only.
