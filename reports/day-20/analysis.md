# Day 20 · Where did R2 miss?

**Two in three misses began before ranking.** For 29,028 buyers the 200 candidates contained none of their purchases. Among buyers where bestsellers beat R2, the pattern reverses. For 1,794 of those 1,795 buyers the pool already contained at least one relevant article. These are different questions for the next development cycle.

## Follow each miss through the pipeline

We used the [saved September 16–22 comparison](../day-19/test.md). An R2 miss means none of a buyer's distinct purchases appeared in the final 12. A buyer with any match counts as a hit, even when other purchases are missing. Of 50,517 eligible buyers, 6,886 had a hit and **43,631 missed**.

| First question that explains the miss | Buyers | Share of misses | Share of all buyers | B0 hit |
| --- | ---: | ---: | ---: | ---: |
| No purchase in B2's 200 candidates | 29,028 | 66.53% | 57.46% | 1 |
| B2 retrieved a purchase but both L3 and R2 missed in the top 12 | 14,267 | 32.70% | 28.24% | 1,658 |
| L3 had a match and R2 displaced every match | 336 | 0.77% | 0.67% | 136 |
| **All misses** | **43,631** | **100%** | **86.37%** | **1,795** |

B2, L3 and R2 share one pool. Its saved Recall@200 tells us whether any purchase entered the pool. The saved lists reveal exact matches in positions 1–12 only. We cannot tell how close the remaining matches were to position 12 or why shoppers chose those products.

- **Retrieval.** Even an oracle choosing 12 items from this pool could match at most 21,489 of 50,517 buyers (42.54%). That ceiling counts buyers with any retrieved purchase. Recall@200 of 23.31% averages the fraction of each buyer's distinct purchases retrieved.
- **Ordering.** Among the 14,267 misses in the second row, B2's original top 12 matched 780 buyers. If the goal is to reduce losses to B0, examine this stage first. It accounts for 1,658 of the 1,795 B0-only hits (92.37%).
- **Protection.** Relative to L3, R2 removed the last match for 336 buyers and added a first match for 93 others. The net cost was 243 hits as catalog coverage rose from 37.87% to 61.58%. Counting only misses would overstate the cost.

## What the 30 cases show

We sorted buyer keys within each failure type and sampled 10 without replacement per type with seed 42. This gave rare displacements the same review time as retrieval failures. Cases 01–10 cover retrieval, 11–20 cover ordering and 21–30 cover protection. Each private note records recency, distinct purchases, the number retrieved, matched ranks under all five methods and how many displayed items changed.

| Diagnostic within a failure type | In the 10 reviewed | Across that entire type |
| --- | ---: | ---: |
| No purchase retrieved · bought multiple distinct items | 3/10 | 17,029/29,028 (58.66%) |
| Retrieved but missed by both lists · B2's original top 12 matched | 0/10 | 780/14,267 (5.47%) |
| Displaced · bestsellers matched | 3/10 | 136/336 (40.48%) |

The first ten cases might suggest retrieval failures usually involve a single purchase. In the full group, most buyers bought multiple distinct articles. The next ten missed every instance where the original B2 list would have matched. Use the [full counts](errors.json) for prevalence. Displacements account for one third of the review by design and only 0.77% of all misses.

## Which customers account for the gain?

| Last purchase | Buyers | R2 only | B0 only | Both hit | Neither hit | Net per 1,000 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| 1–7 days | 12,670 | 3,091 | 477 | 294 | 8,808 | +206.3 |
| 8–30 days | 19,416 | 1,635 | 702 | 590 | 17,055 | +48.1 |
| 31–90 days | 18,431 | 627 | 616 | 649 | 16,539 | +0.6 |
| **All** | **50,517** | **5,353** | **1,795** | **1,533** | **41,836** | **+70.4** |

In the 31–90 day group, 11,567 buyers had no purchase in the pool. Yet all 616 B0-only hits came from buyers who had a purchase somewhere in that pool. Of those, 514 missed under both L3 and R2, and 102 lost their last match to protection. This makes ranking a plausible place to investigate the group's near-zero gain. A future evaluation would have to test that hypothesis.

## How to check the review

The [review code](../../src/day20.py) joins the two private Day 19 tables by unique buyer key. It checks the stored hit flags against the lists and reconciles all five methods' saved means overall and within recency groups. A Tesla T4 independently counted 24 combinations of recency, outcome and B0 hit status. All counts matched the CPU results.

The private notebook keeps the 30 notes in `hm_day20/case_review.md`. The [public checks](../../src/error_report.py) use aggregates only. No new predictions, model selection or Test evaluation occurred. See the [offline recommendation](../offline.md) for the decision and its limits.
