# Day 2 · Can we build weekly customer cohorts from the H&M transactions?

**Yes.** The development history has 31,548,013 purchase rows from September 20, 2018 through September 15, 2020. Every calendar day is represented. Every development purchase maps to exactly one customer and one article. We can build weekly cohorts from purchase dates without dropping shoppers with incomplete profile fields.

These are data preparation checks on the [H&M competition files](https://www.kaggle.com/competitions/h-and-m-personalized-fashion-recommendations/data). They describe the entire pre-holdout history. The eventual 90-day target population will be smaller.

## Integrity checks

| Check | Observed | Implication |
| --- | ---: | --- |
| Distinct customers in development | 1,356,709 | Build each weekly population from purchase history. |
| Distinct products in development | 103,880 | Derive product eligibility from the history available at each cutoff. |
| Customer reference rows | 1,371,980 | All customer IDs are present and unique. |
| Article reference rows | 105,542 | All article IDs are present and unique. Keep them as text. |
| Missing values in the five transaction fields | 0 | No transaction imputation was required. |
| Unmatched customer / article keys | 0 / 0 | Joining either reference table preserves the transaction count. |
| Repeated rows beyond the first in each group | 2,952,510 (9.36%) | Retain the original rows. Deduplicate separately for each metric. |

Two rows match when date, customer, article, price and sales channel all match. The [competition description](https://www.kaggle.com/competitions/h-and-m-personalized-fashion-recommendations/data?select=transactions_train.csv) explains that repeats represent multiple purchases. For weekly ranking labels, count each customer–article pair once. For purchase frequency, count distinct days. Row counts alone do not identify orders.

## Incomplete reference fields

| Table | Field | Missing rows | Share of table |
| --- | --- | ---: | ---: |
| Customers | Active | 907,576 | 66.15% |
| Customers | FN | 895,050 | 65.24% |
| Customers | fashion_news_frequency | 16,009 | 1.17% |
| Customers | age | 15,861 | 1.16% |
| Customers | club_member_status | 6,062 | 0.44% |
| Articles | detail_desc | 416 | 0.39% |

All other reference fields, including `product_code`, had zero missing values. Missing here includes nulls and blank strings. Excluding customers without an activity flag would discard roughly two thirds of customer profiles. Define recency from dated purchases.

**Limits for the planned C3 comparison.** Age is a static snapshot whose value at each historical cutoff is unknown. Track missing age separately, keep those shoppers in the evaluation and document how their list is filled. For variants sharing a product code, first restrict the catalog to articles with purchases in the pre-cutoff history.

## What is available for analysis?

| Private output under `hm_day02/` | Use |
| --- | --- |
| `development/transactions.parquet` | Read with `development_transactions`. Limit initial EDA to August 25, 2020 inclusive. |
| `reference/customers.parquet` and `reference/articles.parquet` | Key checks and descriptive metadata. Keep IDs as strings. |
| `sealed/transactions.parquet` | Reserved for the final comparison, September 16–22, 2020 inclusive. |
| `quality.json` | Aggregate checks from the run. No customer or article records. |

The split verified row conservation and the presence of all seven reserved dates. The audit examined only dates and row counts on the reserved side. The development reader opens exactly one file, with an additional cutoff filter. This separation prevents accidental reads through the normal analysis path. Both partitions remain accessible to the owner of the private notebook.

## Reproducibility

The first private Kaggle run completed on CPU with internet disabled, Python 3.13.18 and DuckDB 1.3.2. The [notebook builder](../../scripts/build_day02_notebook.py) bundles the same [preparation code](../../src/day02.py) and [calendar](../../config.toml) used by the tests. The [run instructions](../reproduction.md#reproduce-day-2-on-kaggle) explain how to regenerate the audit with authorized access.

Two synthetic checks specifically cover leakage. Changing purchases in the reserved week leaves the development rows and report unchanged. Making the reserved file unreadable still allows the development reader to run.
