# Day 3 · Who qualifies for personalized recommendations?

Across eight weekly snapshots, **655,119 distinct shoppers** qualified at least once. The [SQL](../../sql/01_customer_week.sql) produced **4,314,491 unique customer–week pairs**. A shopper can qualify in several weeks, so summing weekly counts would overstate the number of people.

In each training snapshot, about 48–49% of eligible shoppers bought on only one day in the previous 90 days. That day may include several products. When evaluating the repeat-purchase rule, check whether it helps this group as much as it helps shoppers with more purchase days.

## Weekly eligibility

| Prediction date | Role | Eligible shoppers | One purchase day | Share |
| --- | --- | ---: | ---: | ---: |
| 2020-07-29 | Training | 536,292 | 261,414 | 48.74% |
| 2020-08-05 | Training | 542,598 | 260,233 | 47.96% |
| 2020-08-12 | Training | 545,390 | 260,833 | 47.83% |
| 2020-08-19 | Training | 543,310 | 259,790 | 47.82% |
| 2020-08-26 | Validation | 538,096 | 258,797 | 48.09% |
| 2020-09-02 | Validation | 537,243 | 259,364 | 48.28% |
| 2020-09-09 | Validation | 537,556 | 260,138 | 48.39% |
| 2020-09-16 | Holdout history only | 534,006 | 261,216 | 48.92% |

Each row describes information available before its prediction date. The final snapshot uses June 18 through September 15 inclusive. The reserved transactions for September 16–22 stayed unopened. Only the seven development snapshots feed the [outcome analysis](../day-04/weekly_outcomes.md).

## How a shopper enters the table

The key is `(week_start, customer_id)`. For each week, include shoppers with at least one purchase in the preceding 90 days. Exclude purchases on the prediction date itself. The `split` column identifies the snapshot's role.

| Feature | Calculation |
| --- | --- |
| `purchase_days` | Number of distinct dates with purchases inside the window, regardless of items or repeated rows. |
| `last_purchase_date` | Most recent purchase date in the window. |
| `recency_days` | Calendar days between the last purchase and the prediction date, from 1 to 90. |

### Two boundary checks on July 29

For two actual shoppers, we compared the dates in their histories with the SQL output. Identifiers are omitted.

| Last purchase | Days before July 29 | Expected | Actual |
| --- | ---: | --- | --- |
| April 30 | 90 | Include | One row, one purchase day, recency 90 |
| April 29 | 91 | Exclude | No row |

### Independent check on GPU

The private Kaggle run used DuckDB 1.3.2 on CPU to build the table. Separately, [PyTorch on a Tesla T4](../../src/gpu_check.py) accumulated raw transactions into a customer-by-date matrix on CUDA. It counted active dates and located the most recent active day in each window. The eligible IDs, purchase-day counts and recency values matched SQL for all **4,314,491 pairs**, with zero differences.

Notebook version 3 used PyTorch 2.11.0+cu130 and CUDA 13.0. Peak PyTorch allocation was about 560 MiB. The [run instructions](../reproduction.md#reproduce-day-3-on-kaggle) produce two private outputs, `hm_day03/customer_week.parquet` and `hm_day03/weekly_audit.json`. Only aggregate checks are included here.

For the next step, start with the seven training and validation snapshots. Left join outcomes on both customer and week so shoppers with no subsequent purchases remain in the denominator. Keep `holdout_history` out of that join.
