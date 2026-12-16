# Do same-day purchases improve retrieval?

**Keep B2 as the candidate source for the ranking experiment.** At exactly 200 candidates per shopper, B2 recovered 13,201 purchases that B1 missed and displaced 8,682 purchases that B1 found. The net gain was **4,519 matches** over three validation weeks. B2 improved overall Recall@200 and MAP@12 each week.

The gain was uneven. Buyers who had shopped in the past seven days accounted for 3,747 of the additional matches, or 82.9% of the net gain. Among buyers last active 31–90 days earlier, B2 lost 436 matches on balance.

![B2 gained 3,747 item matches for the 1–7 day group and 1,208 for the 8–30 day group. It lost 436 in the 31–90 day group.](item_matches.png)

## What changed in the candidate list?

The comparison covers 168,996 buyer–weeks from August 26 through September 15, 2020. Both methods kept past purchases first. B1 filled the remaining slots with seven-day bestsellers. B2 alternated between bestsellers and articles often bought with the shopper's recent purchases.

Each distinct article purchased by one shopper counts once that week. Of 534,379 such purchases, both lists found 89,658 and both missed 422,838. The remaining purchases appear in the two middle columns below.

| Week starting | Buyers | Only B2 found | Only B1 found | Net items | B1 Recall@200 | B2 Recall@200 | Change (pp) |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 2020-08-26 | 59,580 | 4,497 | 3,101 | +1,396 | 20.176% | 21.326% | +1.150 |
| 2020-09-02 | 56,032 | 4,373 | 2,683 | +1,690 | 21.011% | 22.403% | +1.392 |
| 2020-09-09 | 53,384 | 4,331 | 2,898 | +1,433 | 19.936% | 21.295% | +1.359 |
| **Totals and weekly means** | **168,996** | **13,201** | **8,682** | **+4,519** | **20.374%** | **21.674%** | **+1.300** |

B2 changed the membership of about 30.3 of the 200 slots per buyer–week on average. Reordering an item already in the list does not count as recovering it.

## What reached the first 12 positions?

| Week starting | B1 MAP@12 | B2 MAP@12 | Change | B1 HitRate@12 | B2 HitRate@12 | Change (pp) |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| 2020-08-26 | 0.024036 | 0.024570 | +0.000534 | 9.265% | 9.535% | +0.270 |
| 2020-09-02 | 0.028046 | 0.028729 | +0.000684 | 10.432% | 10.639% | +0.207 |
| 2020-09-09 | 0.030923 | 0.031776 | +0.000853 | 10.818% | 11.136% | +0.318 |
| **Weekly mean** | **0.027668** | **0.028358** | **+0.000690** | **10.171%** | **10.437%** | **+0.265** |

Only B2 had a top-12 match in 1,913 buyer–weeks. Only B1 had one in 1,466. The gain of **447 buyer–weeks** is smaller than the number of additional item matches in the 200 candidates. Some matches sit below rank 12, and several matches for one buyer still count as one hit.

## Where does the trade-off matter?

| Days since last purchase | Buyer–weeks | B1 Recall@200 | B2 Recall@200 | Change (pp) | B1 HitRate@12 | B2 HitRate@12 | Change (pp) |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 1–7 | 42,770 | 25.932% | 29.556% | +3.625 | 21.551% | 22.739% | +1.188 |
| 8–30 | 62,236 | 18.961% | 19.976% | +1.015 | 7.404% | 7.730% | +0.326 |
| 31–90 | 63,990 | 17.996% | 18.015% | +0.019 | 5.210% | 4.793% | −0.417 |

**Why can recall rise while item matches fall?** The 31–90 day group illustrates the difference. Out of 207,227 purchased items, B1 found 35,047 and B2 found 34,611. The pooled share fell from 16.91% to 16.70%. Recall@200 gives every buyer equal weight within a week and each week equal weight in the final mean. A single recovered item counts more for a buyer of one item than for a buyer of ten. With that weighting, recall was nearly flat.

HitRate@12 fell in this group in all three weeks. Test whether a learned ranker can place more relevant items in the first 12 positions using exactly B2's candidates. With a fixed pool it cannot recover purchases absent from that pool. These exploratory validation results do not establish a sales effect or justify a rollout.

## Reproduction and checks

1. For each cutoff, form one basket per customer and date in the preceding 90 days. Dates are a proxy for shopping occasions. Multiple transactions on the same day can merge into one basket. Deduplicate article IDs before counting pairs.
2. Keep neighbors present in at least two baskets. For each source article, retain up to ten by descending basket count, breaking ties by ascending article ID. The [query](../../sql/04_copurchases.sql) partitions source IDs into eight groups so each pair's evidence stays together.
3. Use up to five most recently purchased distinct articles as seeds. Visit each seed's first neighbor before moving to second neighbors. After the repeat purchases, alternate one bestseller with one related item, skipping duplicates. Fill from the remaining source if one runs out. The [settings](../../config.toml) and [merge logic](../../src/copurchase.py) are fixed across weeks.
4. Build both rankings before attaching labels. Both lists contained exactly 200 items for every eligible shopper. The [Day 8 reference](../day-08/baselines.md) reproduced across all nine weekly segments. A Tesla T4 independently recomputed AP, recall and hits for both methods on all 168,996 buyer–weeks.

Changes use unrounded B2 minus B1 values. Rate differences are in percentage points (pp). Counts sum across weeks. The September 16–22 holdout remains closed.

[Aggregate results](copurchases.json) · [Scoring code](../../src/day09.py) · [Tests](../../tests/test_day09.py) · [Run instructions](../../README.md#reproduce-day-9-on-kaggle)
