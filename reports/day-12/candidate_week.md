# Day 12 · What can a ranker learn from the B2 candidates?

**Keep all 168,996 validation buyer–weeks for scoring.** B2 missed every purchase for 99,284 of them. Reordering those lists can never produce a hit. Even perfect ordering would cap mean weekly HitRate@12 at **41.24%**, compared with **10.44%** for the current B2 order. This upper bound assumes that a ranker can always identify a correct candidate when one exists.

![Weekly share of eligible buyers with at least one purchase among the 200 candidates.](candidate_matches.png)

## The training and evaluation populations

The [Day 11 comparison](../day-11/retrieval.md) selected B2. We rebuilt its exact order from each week's preceding 90 days. The private table contains **79,106,600 rows in 198 Parquet files**. Each eligible buyer has 200 distinct candidates. Each row represents one customer, prediction week and article.

| Week starting | Split | Buyer–weeks | Rows | Positive rows | Buyers with no match | Files |
| --- | --- | ---: | ---: | ---: | ---: | ---: |
| 2020-07-29 | Train | 61,477 | 12,295,400 | 31,236 | 39,445 | 31 |
| 2020-08-05 | Train | 55,935 | 11,187,000 | 31,929 | 34,238 | 28 |
| 2020-08-12 | Train | 54,530 | 10,906,000 | 29,237 | 35,232 | 27 |
| 2020-08-19 | Train | 54,595 | 10,919,000 | 29,998 | 34,039 | 27 |
| 2020-08-26 | Validation | 59,580 | 11,916,000 | 35,876 | 35,071 | 30 |
| 2020-09-02 | Validation | 56,032 | 11,206,400 | 34,773 | 32,491 | 28 |
| 2020-09-09 | Validation | 53,384 | 10,676,800 | 32,210 | 31,722 | 27 |
| **Total** | | **395,533** | **79,106,600** | **225,259** | **242,238** | **198** |

- **Train.** Of 226,537 buyer–weeks, 83,583 contain both positive and negative examples. These supply 16,716,600 rows for pairwise learning. Drop constant-label groups only during fitting. Keep the stored data complete.
- **Validation.** Retain all 33,799,200 rows. Within each buyer–week, count each purchased article once, including purchases absent from the candidate list. Use the full [Day 4 labels](../day-04/weekly_outcomes.md) when scoring. A missed buyer contributes zero.
- **Different denominators.** A positive row means the buyer purchased that specific candidate. Only 0.270% of Train rows are positive. The match chart instead counts buyers with at least one positive row. Recall@200 averages the fraction of distinct purchases found for each buyer within each week.

## Feature definitions

The [feature builder](../../src/candidate_features.py) uses the same B2 sources as the [retrieval baseline](../day-09/copurchases.md). All dates are relative to the prediction date. Windows include the lower boundary and exclude the prediction date. Source ranks start at 1. A missing source rank is 0. An article can have several source ranks on one row.

| Model input | Definition at the cutoff |
| --- | --- |
| `repeat_rank` | Rank among the buyer's distinct prior articles, most recently purchased first. Article ID breaks ties. |
| `popular_rank` | Rank among the top 200 items by distinct buyers in the last seven days. Article ID breaks ties. |
| `copurchase_rank` | Position in the deduplicated co-purchase stream from up to five recent seeds, before merging with popularity. |
| `buyer_days_90d`, `buyer_recency_days` | Number of distinct shopping dates and days since the buyer's last purchase. |
| `pair_days_90d`, `pair_recency_days` | Same measures for this buyer and article. Both are 0 for an unseen pair. |
| `buyers_7d`, `buyers_90d` | Distinct historical shoppers for the article over each window, including people who do not buy during the label week. |
| `item_recency_days` | Days since the most recent purchase of this article by any shopper in the preceding 90 days. |
| `price_gap` | Absolute difference between the article's and buyer's 90-day average transaction prices, in the dataset's price units. Each transaction contributes once to its mean. |

Use the explicit list of 11 model inputs in `FEATURES`. Keep `customer_id`, `week_start` and `article_id` as the key. Reserve `b2_rank` for reproducing the baseline and breaking score ties. The binary `target` indicates a purchase during the following seven days. IDs, the date, the merged rank and the target are excluded from the model inputs.

## Checks and handoff

1. **Time separation.** Only the offline buyer list uses knowledge of who bought that week. The [SQL](../../sql/07_candidate_features.sql) and B2 sources use pre-cutoff events. Look up purchased article IDs after fixing the rankings. A live service would score all eligible shoppers. The reserved September 16–22 transactions stayed closed.
2. **Leakage test.** The [synthetic tests](../../tests/test_day12.py) change future prices and items, add a new shopper and check the eligible histories, ordered candidates and every feature for fixed buyers. Another test rebuilds the weekly labels and Parquet files after adding two copies of a purchase. One target changes. The other columns remain identical.
3. **Unique keys and batch integrity.** One ordered pass per week partitions distinct buyers into disjoint batches of at most 2,048. B2 duplicates are rejected before flattening. The [writer](../../src/day12.py) reads every Parquet batch back, checks the date and compares every ID, rank, feature and target with its source array. The output directory appears only after all weeks pass.
4. **Score parity.** DuckDB 1.3.2 and NumPy 2.1.3 built the partitions. PyTorch on a Tesla T4 independently checked AP, recall and hit for all 395,533 buyer–weeks. All validation B2 metrics reproduced Day 11, including Recall@200 of 21.6745%. Reordering the same candidates must preserve that recall.
5. **Reading the data.** The private Kaggle path is `hm_day12/candidate_week/<split>/<YYYY-MM-DD>/part-*.parquet`. Files occupy 481.2 MiB with Zstandard compression. Keep each buyer–week together and order by `week_start, customer_id, b2_rank` when combining files. The same buyer can appear in multiple weeks.

[Aggregate audit](candidate_audit.json) · [Kaggle builder](../../scripts/build_day12_notebook.py) · [Run instructions](../reproduction.md#reproduce-day-12-on-kaggle)
