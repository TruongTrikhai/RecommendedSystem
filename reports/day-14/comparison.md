# Does LambdaRank beat B2 on the same 200 candidates?

**L3 ranked purchases best in all three validation weeks. Catalog coverage still blocks the Test run.** Compared with B2, mean MAP@12 rose from 0.028358 to **0.032286** (+13.85% relative). HitRate@12 rose from 10.44% to **12.60%**, or about **22 more buyers with a match per 1,000**. L3 showed only 40.94% of the eligible catalog, below the 61.30% minimum implied by the coverage rule.

![L3 led all methods in each validation week with MAP@12 of 0.028043, 0.032684 and 0.036130.](weekly_map.png)

## Three trials, one selection

We reused the saved [Day 13 model](../day-13/lambdarank.md) as L1. After seeing L1 lose to B2, we chose two further training cutoffs to compare a stronger focus on the first few ranks with a full-list comparison. We fixed both values before fitting either new model. Only LightGBM's `lambdarank_truncation_level` varied. Each model still scored all 200 candidates for the same 12 display slots.

| Trial | Training cutoff | Fit (s) | Aug 26 MAP | Sep 02 MAP | Sep 09 MAP | Mean MAP@12 | Mean HitRate@12 | Mean coverage |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| L1 | 15 | 109.34 | 0.023346 | 0.027626 | 0.029119 | 0.026697 | 10.32% | 39.46% |
| L2 | 3 | 89.83 | 0.015967 | 0.017802 | 0.019043 | 0.017604 | 7.93% | 44.91% |
| L3 | 200 | 274.21 | 0.028043 | 0.032684 | 0.036130 | 0.032286 | 12.60% | 40.94% |

Each week counts equally. We selected one configuration using the unrounded mean MAP@12, with earlier trials winning exact ties. L3 represents L in all weeks. We then compared B1, B2 and L in that tie order under the [decision protocol](../day-01/brief.md#decision-protocol). B0 is the shared bestseller baseline. Reusing Validation for model selection can make the winning score optimistic. The reserved September 16–22 week remains closed.

## Weekly comparison

| Week starting | Method | MAP@12 | HitRate@12 | Recall@200 | Coverage | Repeat share |
| --- | --- | ---: | ---: | ---: | ---: | ---: |
| Aug 26 | B0 | 0.007119 | 5.88% | 17.5687% | 0.03% | 0.46% |
| Aug 26 | B1 | 0.024036 | 9.26% | 20.1758% | 65.08% | 62.16% |
| Aug 26 | B2 | 0.024570 | 9.54% | 21.3257% | 65.44% | 62.16% |
| Aug 26 | L (L3) | 0.028043 | 11.51% | 21.3257% | 41.64% | 30.42% |
| Sep 02 | B0 | 0.007078 | 6.59% | 17.8406% | 0.03% | 0.61% |
| Sep 02 | B1 | 0.028046 | 10.43% | 21.0105% | 64.70% | 61.85% |
| Sep 02 | B2 | 0.028729 | 10.64% | 22.4027% | 65.08% | 61.85% |
| Sep 02 | L (L3) | 0.032684 | 12.67% | 22.4027% | 40.51% | 27.36% |
| Sep 09 | B0 | 0.006681 | 5.91% | 16.5294% | 0.03% | 0.72% |
| Sep 09 | B1 | 0.030923 | 10.82% | 19.9361% | 63.79% | 62.13% |
| Sep 09 | B2 | 0.031776 | 11.14% | 21.2951% | 64.19% | 62.13% |
| Sep 09 | L (L3) | 0.036130 | 13.62% | 21.2951% | 40.69% | 28.74% |
| **Mean** | B0 | 0.006959 | 6.13% | 17.3129% | 0.03% | 0.59% |
| **Mean** | B1 | 0.027668 | 10.17% | 20.3742% | 64.52% | 62.04% |
| **Mean** | B2 | 0.028358 | 10.44% | 21.6745% | 64.91% | 62.04% |
| **Mean** | L (L3) | 0.032286 | 12.60% | 21.6745% | 40.94% | 28.84% |

The [comparison](../../src/day14.py) rebuilt B0, B1 and B2 from pre-week history. Every B2 list matched the stored [Day 12 order](../day-12/candidate_week.md) position by position. All three rankers preserved each buyer's candidate set and Recall@200. The gain therefore came from changing which products appeared near the top.

- **Denominators.** Each method scored 59,580, 56,032 and 53,384 eligible buyers in the three weeks. All 99,284 buyer–weeks with no B2 candidate matching a purchase scored zero for B2 and every reranker. The [weekly scorer](../../src/metrics.py) includes distinct purchases outside the pool in the purchase denominator.
- **Paired hits.** Across 168,996 buyer–weeks, L3 alone found a top-12 match for 6,010 and B2 alone for 2,371. The net gain was 3,639 buyer–weeks. The headline rate averages weekly differences. A customer can appear in multiple weeks.
- **Concentration.** Coverage measures the share of historical articles shown at least once in the top 12. Repeat share counts slots occupied by items the buyer purchased in the preceding 90 days. L3 reduced repeat share by 33.21 percentage points versus B2 while showing a narrower range of products. These offline results cannot establish a sales effect.

## What prevents advancing to Test?

L3's mean HitRate@12 exceeded B0 by 19.65, 3.34 and 0.65 percentage points in the 1–7, 8–30 and 31–90 day groups respectively. No group triggered the fallback to B0. Under the current rule the combined list would therefore match L3.

The [coverage check](../../src/protocol.py) divides L3's mean weekly coverage by B1's. L3 retained **63.46%** of B1's coverage, below the **95%** requirement. At B1's 64.52% coverage, the required absolute coverage is 61.30%. Keep the holdout closed and investigate repeat-purchase features before freezing a policy.

## Runtime and reproducibility

The Kaggle run took **912.79 seconds** from preparation through validation. Loading the shared training arrays took 47.73 seconds. L2 and L3 fit in 89.83 and 274.21 seconds. L1's 109.34 seconds in the trial table came from the original Day 13 run and are excluded from the Day 14 total.

| Week | Shared (s) | B0 | B1 | B2 | L1 | L2 | L3 | Score and verify | Total (s) |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Aug 26 | 23.27 | 0.009 | 2.016 | 29.731 | 25.411 | 27.274 | 21.996 | 41.18 | 175.22 |
| Sep 02 | 21.49 | 0.009 | 2.052 | 30.067 | 23.515 | 24.239 | 20.219 | 38.73 | 163.14 |
| Sep 09 | 21.23 | 0.010 | 0.868 | 29.179 | 22.290 | 24.461 | 19.285 | 37.12 | 158.35 |

All timings are in seconds. Shared work covers history, popularity and candidate file reads and checks. B0 assigns the shared list, B1 builds the purchase-first lists, and B2 adds neighbor construction and merging. L1–L3 each measure prediction and reordering of saved candidates. These are incremental batch costs. Totals also include label reads, comparisons and reporting overhead. Day 12 feature generation is separate.

- All trials used the same 11 features, 83,583 mixed-label training groups and 16,716,600 rows from four weeks. The [configuration](../../config.toml) fixes 80 rounds, learning rate 0.05, 31 leaves at most, `min_data_in_leaf=250`, `max_bin=63`, two threads and seed 42. Validation labels were read for scoring after the lists were fixed.
- LightGBM 4.6.0 used its GPU learner with double precision. DuckDB 1.3.2 and NumPy 2.1.3 prepared the inputs. PyTorch on a Tesla T4 sorted predictions and independently checked AP, hit and recall for **1,013,976 buyer–method pairs**. L1 reproduced its original weekly scores.
- [Reproduce on Kaggle](../reproduction.md#reproduce-day-14-on-kaggle) · [Notebook builder](../../scripts/build_day14_notebook.py) · [Aggregate results and timings](validation_comparison.json) · [Selection and replay tests](../../tests/test_day14.py)
