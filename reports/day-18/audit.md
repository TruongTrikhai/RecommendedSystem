# Day 18 · Did the replay count the right buyers?

**Keep all 168,996 eligible buyer–weeks.** The frozen L3 ranker achieved **12.60% HitRate@12** across three equally weighted validation weeks. Dropping the 99,284 buyer–weeks with no purchase in B2's candidates would make the same recommendations appear to achieve **30.57%**.

## What the denominator changes

L3 can only reorder articles retrieved by B2. Every buyer missed by B2 must have zero AP, hit and recall under L3. Dropping these buyers conditions the evaluation on retrieval already succeeding.

| Week starting | Eligible buyers | No B2 match | Buyers with a top-12 hit | Correct HitRate | If misses were dropped |
| --- | ---: | ---: | ---: | ---: | ---: |
| Aug 26 | 59,580 | 35,071 | 6,857 | 11.51% | 27.98% |
| Sep 2 | 56,032 | 32,491 | 7,097 | 12.67% | 30.15% |
| Sep 9 | 53,384 | 31,722 | 7,272 | 13.62% | 33.57% |
| Equal-week mean | | | | **12.60%** | **30.57%** |

On August 26, the correct denominator was 59,580. Filtering it to 24,509 would leave all 6,857 hits intact. The last column illustrates the resulting bias. The [published comparison](../day-17/replay.md) retains all buyers.

## Who counted?

| Week starting in 2020 | History, inclusive | Eligible shoppers | All weekly buyers | Buyers outside eligibility | Eligible purchase rate |
| --- | --- | ---: | ---: | ---: | ---: |
| Aug 26 | May 28 – Aug 25 | 538,096 | 80,253 | 20,673 | 11.07% |
| Sep 2 | Jun 4 – Sep 1 | 537,243 | 75,822 | 19,790 | 10.43% |
| Sep 9 | Jun 11 – Sep 8 | 537,556 | 72,019 | 18,635 | 9.93% |

Eligibility requires a purchase in the previous 90 days. The purchase rate uses all eligible shoppers. Ranking scores use only those who bought during the following seven days. Buyers can appear in several weeks. Counts reconcile with the [weekly outcomes](../day-04/weekly_outcomes.md) and [recency groups](../day-06/behavior_summary.json).

There were 534,379 distinct buyer–article purchases across the three weeks. Of these, 431,520 fell outside the corresponding buyer's B2 list, including 25,076 for articles absent from the weekly catalog. These purchases remained in the ground truth. This item count uses a different denominator from buyer-averaged Recall@200.

## How we checked for leakage and reproducibility

1. The [audit](../../src/day18.py) read the development partition and independently grouped the raw purchases. For each cutoff it materialized a separate 90-day history, then removed the source view before feature generation. The offline buyer IDs limit which lists are built. Catalog and popularity statistics still use everyone in the history.
2. We compared all 33,799,200 candidate positions and 371,791,200 model input values at float32 precision against the [Day 12 partitions](../day-12/candidate_week.md). The frozen LightGBM model scored both versions on CPU. A Tesla T4 sorted the rebuilt scores and the CPU sorted the archived ones. Every full B2 and L3 order matched.
3. Weekly metrics for all five methods matched the previous run. Both H minus B0 estimates and their 95% intervals reproduced the results from [Day 17](../day-17/validation.json). This rerun reused the frozen bootstrap implementation. The [synthetic tests](../../tests/test_day18.py) also changed label-week purchases, corrupted a feature and swapped candidate positions. The full Kaggle audit took 626.97 seconds.

**Keep Test closed.** These checks support the integrity of the validation replay. They do not provide independent evidence of future performance. H retained 63.46% of B1's catalog coverage, below the [95% requirement](../day-16/decision.md). The audit used no reserved-week outcomes and changed no selection rule.

[Aggregate audit](audit.json) · [Reproduction instructions](../reproduction.md#verify-the-day-18-audit)
