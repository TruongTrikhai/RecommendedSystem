# Day 17 · Replaying the frozen policy on Validation

**The replay reproduced all five methods across all three weeks. Test stays closed.** H matched purchases for about 65 more buyers per 1,000 than the shared bestseller list B0, averaging weeks equally. H retained 63.46% of B1's catalog coverage against the 95% minimum. The [Day 16 decision](../day-16/decision.md) still applies.

## How much did H gain over B0?

The table reports H minus B0. HitRate differences are in percentage points. Each interval describes one validation week.

| Week starting | Buyers | ΔMAP@12 | 95% interval | ΔHitRate@12 | 95% interval |
| --- | ---: | ---: | ---: | ---: | ---: |
| 2020-08-26 | 59,580 | +0.020924 | [+0.019845, +0.021976] | +5.63 | [+5.35, +5.90] |
| 2020-09-02 | 56,032 | +0.025606 | [+0.024491, +0.026768] | +6.07 | [+5.75, +6.39] |
| 2020-09-09 | 53,384 | +0.029450 | [+0.028146, +0.030732] | +7.71 | [+7.38, +8.04] |

![Paired differences by validation week with 95% bootstrap intervals](intervals.png)

H uses L3 for all three recency groups. Relative to its own candidate rule B2, L3 improved mean MAP@12 by 0.003927 with Recall@200 unchanged at 21.67%. This secondary comparison isolates ordering.

**Interpretation.** These intervals describe buyer sampling variation conditional on the selected policy and each observed week. The same weeks informed selection, and a buyer can appear in multiple weeks. We report no pooled interval or independent confirmation. A match to a historical purchase cannot establish that showing a recommendation caused a sale.

## What did the replay check?

1. **Rebuild from transactions.** The [runner](../../src/day17.py) reads the development file, runs the original [eligibility](../../sql/01_customer_week.sql) and [outcome](../../sql/02_weekly_outcomes.sql) queries for Validation, then reconstructs [co-purchases](../../sql/04_copurchases.sql) and [features](../../sql/07_candidate_features.sql) from pre-cutoff history. All 168,996 buyer–weeks count, including 99,284 with zero B2 matches.
2. **Verify the ranking.** Check the [frozen configuration and model digest](../../frozen.json) before reading transactions. LightGBM 4.6.0 scores the original weights on CPU. CUDA on a Tesla T4 sorts the scores and independently verifies AP, hit and recall for 844,980 buyer–method observations. Weekly and recency-group summaries match [Day 15](../day-15/ablation.json). The replay took 441.36 seconds.
3. **Pair by buyer.** Subtract each buyer's B0 scores from their H scores. Sort IDs and initialize seed 42 for each week. Draw the week's buyer count with replacement 2,000 times, sharing each draw across AP@12 and Hit@12. Use linearly interpolated 2.5th and 97.5th percentiles.
4. **Test identical inputs.** Give the same four synthetic buyers different scores from each other, then reverse the order of the second copy. Both point differences are exactly **0** and both 95% intervals are exactly **[0, 0]**. Any nonzero result stops the run.

[Aggregate results](validation.json) · [Reproduction instructions](../../README.md#replay-day-17-on-validation)

The public checks reproduce the control and reconcile point estimates, cohorts and coverage with prior reports. Recomputing the buyer-level intervals requires the private Kaggle inputs. The replay never fits a model or scores the reserved week.
