# Day 3 · Who qualifies for personalized recommendations?

Across six weekly snapshots, **629,780 distinct shoppers** qualified at least once. The [SQL](../../sql/01_customer_week.sql) produced **3,235,601 unique customer–week pairs**. A shopper can qualify in several weeks, so summing weekly counts would overstate the number of people.

In each training snapshot, about 48% of eligible shoppers bought on only one day in the previous 90 days. That day may include several products. When evaluating the repeat-purchase rule, check whether it helps this group as much as it helps shoppers with more purchase days.

## Weekly eligibility

| Prediction date | Role | Eligible shoppers | One purchase day | Share |
| --- | --- | ---: | ---: | ---: |
| 2020-08-12 | Training | 545,390 | 260,833 | 47.83% |
| 2020-08-19 | Training | 543,310 | 259,790 | 47.82% |
| 2020-08-26 | Validation | 538,096 | 258,797 | 48.09% |
| 2020-09-02 | Validation | 537,243 | 259,364 | 48.28% |
| 2020-09-09 | Validation | 537,556 | 260,138 | 48.39% |
| 2020-09-16 | Holdout history only | 534,006 | 261,216 | 48.92% |

Each row describes information available before its prediction date. The final snapshot uses June 18 through September 15 inclusive. The reserved transactions for September 16–22 stayed unopened. A later step will measure how many eligible shoppers buy during the following week.

## How a shopper enters the table

The key is `(week_start, customer_id)`. For each week, include shoppers with at least one purchase in the preceding 90 days. Exclude purchases on the prediction date itself. The `split` column identifies the snapshot's role.

| Feature | Calculation |
| --- | --- |
| `purchase_days` | Number of distinct dates with purchases inside the window, regardless of items or repeated rows. |
| `last_purchase_date` | Most recent purchase date in the window. |
| `recency_days` | Calendar days between the last purchase and the prediction date, from 1 to 90. |

### Two boundary checks on August 12

For two actual shoppers, we compared the dates in their histories with the SQL output. Identifiers are omitted.

| Last purchase | Days before August 12 | Expected | Actual |
| --- | ---: | --- | --- |
| May 14 | 90 | Include | One row, one purchase day, recency 90 |
| May 13 | 91 | Exclude | No row |

### Independent check on GPU

The private Kaggle run used DuckDB 1.3.2 on CPU to build the table. Separately, [PyTorch on a Tesla T4](../../src/gpu_check.py) accumulated raw transactions into a customer-by-date matrix on CUDA. It counted active dates and located the most recent active day in each window. The eligible IDs, purchase-day counts and recency values matched SQL for all **3,235,601 pairs**, with zero differences.

Notebook version 2 used PyTorch 2.11.0+cu130 and CUDA 13.0. Peak PyTorch allocation was about 529 MiB. The [run instructions](../../README.md#reproduce-day-3-on-kaggle) produce two private outputs, `hm_day03/customer_week.parquet` and `hm_day03/weekly_audit.json`. Only aggregate checks are included here.

For the next step, start with the five training and validation snapshots. Left join outcomes on both customer and week so shoppers with no subsequent purchases remain in the denominator. Keep `holdout_history` out of that join.
