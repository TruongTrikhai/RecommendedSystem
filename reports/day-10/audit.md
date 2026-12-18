# Independent check of the September 9–15 validation week

**The audit found no discrepancies in the checked week.** A second implementation reproduced the ordered lists for all 537,556 eligible shoppers and the scores for all 53,384 buyers across B0, B1 and B2. Keep B2's candidate rule unchanged for the ranking experiment. The September 16–22 holdout remains closed.

## Who is represented?

The audit used June 11 through September 8, 2020 for history. September 9 was the first prediction day and September 15 the last label day. This is the last validation week, adjacent to the holdout boundary.

| Question | Numerator | Denominator | Result |
| --- | ---: | ---: | ---: |
| What fraction of eligible shoppers bought during the week? | 53,384 buyers | 537,556 eligible shoppers | 9.93% |
| How many of the week's buyers had no purchases in the prior 90 days? | 18,635 buyers | 72,019 buyers | 25.88% |
| How many eligible buyers' purchases fell outside the historical catalog? | 9,472 distinct buyer–article pairs | 168,706 pairs | 5.61% |

The 18,635 buyers outside the cohort could include first-time shoppers and returning shoppers with longer gaps. Use a bestseller fallback for them and measure its performance separately. The 9,472 out-of-catalog purchases belonged to eligible shoppers. They stayed in the ranking denominators even though no method could retrieve them.

## Scores for this week

| Method | MAP@12 | Recall@200 | HitRate@12 |
| --- | ---: | ---: | ---: |
| B0 · Bestsellers | 0.006681 | 16.529% | 5.908% |
| B1 · Past purchases first | 0.030923 | 19.936% | 10.818% |
| B2 · Add co-purchases | 0.031776 | 21.295% | 11.136% |

**Why B2 has two different retrieval percentages.** B2 found 32,210 of 168,706 purchased items, counting each article once per buyer. That gives 19.09% when each item has equal weight. Averaging each buyer's own fraction gives **21.295% Recall@200**. The project uses the second calculation so shoppers with large baskets receive the same weight as everyone else.

## Which purchases moved in or out?

| Days since last purchase | Found by both | B1 only | B2 only | Missed by both | Net change |
| --- | ---: | ---: | ---: | ---: | ---: |
| 1–7 | 8,796 | 573 | 1,760 | 31,398 | +1,187 |
| 8–30 | 9,513 | 1,124 | 1,550 | 49,062 | +426 |
| 31–90 | 9,570 | 1,201 | 1,021 | 53,138 | −180 |
| **All** | **27,879** | **2,898** | **4,331** | **133,598** | **+1,433** |

B2's net gain of 1,433 matches masks a loss of 180 in the 31–90 day group. A ranker can move retrieved articles into the first 12 positions. Recovering missing articles requires changing the candidate pool. Keep the two stages separate when diagnosing errors.

## What the audit checks

1. **History and labels.** DuckDB reads and sorts the Day 2 development transactions. The [Python reference](../../src/reference_week.py) groups raw rows by shopper and date, rebuilds eligibility and last purchases, and deduplicates future purchases. The [audit](../../src/day10.py) compares histories and recency with the baseline pipeline and every buyer's set of labels with Day 4.
2. **Retrieval.** Python counts unordered pairs once per shopper and day, then expands qualifying pairs in both directions. The support counts and ordered neighbors matched the [partitioned SQL](../../sql/04_copurchases.sql) for 178,126 directed links across 24,203 source articles. The reference builds B2 with alternating queues. All 1,612,668 ordered lists matched exactly, including those of nonbuyers.
3. **Scoring.** The reference locates each purchased item in the ranked list and computes precision at its hit positions. All 160,152 buyer–method score sets agreed with [Day 7](../../src/metrics.py) within an absolute tolerance of 10⁻¹². CUDA separately classified purchases into the four outcomes above and checked counts for every buyer.
4. **Regression checks.** [Synthetic tests](../../tests/test_day10.py) change label-week transactions, corrupt a label without changing its count, alter pair support and reorder a nonbuyer's list. CI also reconciles the published overall and segment scores against [Day 8](../day-08/validation.json) and [Day 9](../day-09/copurchases.json).

Both implementations share the Day 2 Parquet data and project configuration. This check covers one validation week and cannot detect every possible error in ingestion or establish an effect on sales.

## Memory and runtime

The private Kaggle run took 185.39 seconds for the audit. Peak process memory was 4.64 GiB, including Python and DuckDB. The 4 GB limit applies to DuckDB's memory manager. Peak allocated PyTorch tensors on the Tesla T4 used 4.21 MiB. These are separate measurements from one run.

This audit checked all 537,556 eligible shoppers. At 200 candidates each, storing every list would create 107,511,200 rows. For offline training and scoring, materialize `candidate_week` only for the 53,384 eligible buyers, at most **10,676,800 rows** for this week. The three validation weeks together need at most 33,799,200 rows. A live system must serve all eligible shoppers.

Build the catalog, popularity and co-purchases from the full pre-cutoff history. Limit storage by processing one week at a time and writing private Parquet batches. Check the customer–week–article key before attaching item labels. Keep every scored buyer, even with zero matches, and measure coverage over the same buyers. When changing label-week transactions to test for leakage, compare features and rankings on a fixed cohort with fixed model weights. Separately check that pre-cutoff eligibility is unchanged.

[Aggregate audit](week_audit.json) · [Run instructions](../reproduction.md#reproduce-the-day-10-audit)
