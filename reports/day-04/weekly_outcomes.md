# Day 4 · What did eligible shoppers buy in the next seven days?

Across the seven development weeks, shoppers bought something in **10.46% of eligible customer–weeks**. Only **3.55% of purchased item labels** matched an article the same customer had bought in the previous 90 days.

This leaves a large share of purchases beyond the reach of a list restricted to previously bought articles. Keep the popularity fallback in B1 and measure whether co-purchases in B2 help retrieve these other items. The observed purchase rate cannot establish what a recommendation caused.

## Two questions, two denominators

| Week starting | Eligible shoppers | Buyers | Purchase rate | Purchased pairs | Repeat pairs | Repeat share |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| 2020-07-29 | 536,292 | 61,477 | 11.46% | 212,783 | 7,137 | 3.35% |
| 2020-08-05 | 542,598 | 55,935 | 10.31% | 192,247 | 6,869 | 3.57% |
| 2020-08-12 | 545,390 | 54,530 | 10.00% | 181,443 | 7,299 | 4.02% |
| 2020-08-19 | 543,310 | 54,595 | 10.05% | 174,287 | 6,252 | 3.59% |
| 2020-08-26 | 538,096 | 59,580 | 11.07% | 189,345 | 5,878 | 3.10% |
| 2020-09-02 | 537,243 | 56,032 | 10.43% | 176,328 | 6,162 | 3.49% |
| 2020-09-09 | 537,556 | 53,384 | 9.93% | 168,706 | 6,399 | 3.79% |
| **Pooled** | 3,780,485 | 395,533 | 10.46% | 1,295,139 | 45,996 | 3.55% |

The first four weeks are for training and the last three for validation. Pooled rates divide the summed numerators by their respective summed denominators. A customer can contribute once to each eligible week.

- **Purchase rate** counts customer–weeks with at least one purchase divided by all eligible customer–weeks. The left join retained all 3,384,952 customer–weeks without a purchase.
- **Repeat share** counts customer–article pairs that also occurred during the preceding 90 days, divided by all distinct purchased pairs within each week. Someone buying three different articles contributes three labels. An article bought earlier than the 90-day window alone counts as new within the window.

The 1,442,579 eligible transaction rows yielded 1,295,139 weekly item labels. Collapsing an additional 147,440 occurrences prevents buying the same article several times in one week from increasing its weight. Of the labels, 1,249,143 were new to that shopper within the window. This definition makes no claim about when an item entered the catalog.

## Who falls outside the 90-day cohort?

Count all distinct buyers in each label week, then subtract the buyers with qualifying history. Offer bestsellers to the remaining shoppers. Exclude them from the personalized ranking comparison.

| Week starting | All buyers | Outside cohort | Outside share |
| --- | ---: | ---: | ---: |
| 2020-07-29 | 82,802 | 21,325 | 25.75% |
| 2020-08-05 | 74,833 | 18,898 | 25.25% |
| 2020-08-12 | 71,094 | 16,564 | 23.30% |
| 2020-08-19 | 72,035 | 17,440 | 24.21% |
| 2020-08-26 | 80,253 | 20,673 | 25.76% |
| 2020-09-02 | 75,822 | 19,790 | 26.10% |
| 2020-09-09 | 72,019 | 18,635 | 25.88% |

## Checks and handoff

The [SQL](../../sql/02_weekly_outcomes.sql) builds one label per week, customer and article. For a week starting on August 12, history runs from May 14 through August 11, and purchases from August 12 through August 18 determine the labels. A first purchase on August 12 followed by another on August 18 remains a single new item if the shopper had no earlier purchase of it during the history window.

The [100-shopper test](../../tests/test_day04.py) has 20 buyers and five buyers with at least one top-12 match. It yields a purchase rate of 20/100 and a HitRate@12 of 5/20. Tests also cover same-day duplicates, the 90-day boundary, a week with zero buyers, and an unreadable holdout.

Kaggle notebook version 2 used the Day 2 development partition and the Day 3 snapshots. DuckDB 1.3.2 preserved the seven weekly key sets exactly. [PyTorch on a Tesla T4](../../src/gpu_outcomes.py) reconstructed eligibility and purchase labels from dated events. It matched all 3,780,485 customer–weeks and 1,295,139 item labels, including repeat flags and transaction multiplicities. No September 16 snapshot or reserved purchases entered the outcome tables.

| Private output | Key and purpose |
| --- | --- |
| `weekly_outcomes.parquet` | One row per customer and week. Use `bought_7d`, `items_7d`, `repeat_items_7d` and `new_items_7d` as outcomes only. |
| `weekly_items.parquet` | One row per customer, week and article. `is_repeat` records whether the shopper bought the same article in the prior 90 days. `purchase_rows` keeps the original multiplicity for auditing. |
| `outcomes_audit.json` | Aggregate totals and GPU checks used for this report. See the [run instructions](../reproduction.md#reproduce-day-4-on-kaggle). |
