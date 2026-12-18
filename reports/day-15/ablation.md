# Do repeat-purchase features explain the coverage gap?

**Keep the three repeat features in L3. Keep Test closed.** Removing the features reduced mean MAP@12 by 28.96% and lowered catalog coverage from 40.94% to 32.26%. The refit lost accuracy and exposed fewer products in every validation week.

**Policy H uses L3 for all three groups.** Mean HitRate@12 exceeded the bestseller baseline B0 by 19.65, 3.34 and 0.65 percentage points for buyers last active 1–7, 8–30 and 31–90 days ago, respectively. No group triggered the 0.5-point fallback rule. H retained **63.46%** of B1's coverage, short of the required 95%. At B1's 64.52% coverage, H needed 61.30%. The shortfall is 20.35 percentage points using unrounded values.

![The full model found a top-12 match for an additional 43.8 buyers per 1,000 in the 1–7 day group, 9.0 in the 8–30 day group and 2.7 in the 31–90 day group.](repeat_features.png)

## What changed in the refit?

We removed three direct signals of a customer's previous purchases of an article. They are its purchase-history rank (`repeat_rank`), the number of distinct days the pair occurred (`pair_days_90d`) and the time since its last occurrence (`pair_recency_days`). We retrained with the eight remaining [historical features](../day-12/candidate_week.md#feature-definitions) and the same L3 settings.

Both models ranked the same 200 B2 items per buyer. B2 retrieval still uses purchase history and its order breaks score ties. The comparison measures the predictive value of giving the ranker those three columns together under this pipeline. It cannot isolate a single feature's effect or establish a causal change in purchases.

| Week starting | Full MAP@12 | Reduced MAP@12 | Full hit rate | Reduced hit rate | Full coverage | Reduced coverage |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Aug 26 | 0.028043 | 0.020405 | 11.51% | 10.07% | 41.64% | 33.40% |
| Sep 02 | 0.032684 | 0.023418 | 12.67% | 11.38% | 40.51% | 31.47% |
| Sep 09 | 0.036130 | 0.024986 | 13.62% | 11.72% | 40.69% | 31.90% |
| **Mean** | 0.032286 | 0.022936 | 12.60% | 11.06% | 40.94% | 32.26% |

Recall@200 stayed at 21.6745% for B2 and both models. The share of displayed slots occupied by items the buyer had previously purchased fell from 28.84% to 23.47% in the reduced model. Showing fewer repeats did not expand the range of products shown across buyers.

## Within each recency group

| Last purchase | Buyer–weeks | Full MAP@12 | Reduced MAP@12 | Full hit rate | Reduced hit rate | B0 hit rate | H coverage | B1 coverage |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 1–7 days | 42,770 | 0.086118 | 0.057993 | 25.62% | 21.24% | 5.98% | 33.86% | 46.19% |
| 8–30 days | 62,236 | 0.019096 | 0.014722 | 9.54% | 8.64% | 6.20% | 30.12% | 48.58% |
| 31–90 days | 63,990 | 0.008857 | 0.007315 | 6.81% | 6.55% | 6.16% | 14.86% | 42.03% |

Hit rates refer to at least one purchase in the top 12. Group coverage uses the full weekly historical catalog as the denominator. The full model had higher MAP@12 in all nine group–week comparisons. There was one reversal on HitRate@12. For the 31–90 day group in the week of September 2, the reduced model reached 6.60% versus 6.42% for L3.

## Contributions to the overall change

The most recent group accounted for 25.31% of buyer–weeks and **76.58% of the mean MAP@12 gap between the full and reduced models**. It also accounted for 79.31% of the MAP@12 gain of H over B0.

| Comparison | 1–7 days | 8–30 days | 31–90 days | Total |
| --- | ---: | ---: | ---: | ---: |
| Full − reduced · MAP@12 | +0.007160 | +0.001608 | +0.000581 | +0.009350 |
| Full − reduced · hits per 1,000 | +11.12 | +3.32 | +1.00 | +15.43 |
| Full − B2 · MAP@12 | +0.002257 | +0.000961 | +0.000710 | +0.003927 |
| Full − B2 · hits per 1,000 | +7.33 | +6.66 | +7.63 | +21.62 |
| H − B0 · MAP@12 | +0.020086 | +0.004348 | +0.000892 | +0.025327 |
| H − B0 · hits per 1,000 | +49.96 | +12.29 | +2.46 | +64.72 |

For each week, multiply the group's difference in MAP@12 or HitRate@12 by its share of that week's buyers. Then average these contributions across the three weeks with equal weights. For example, the full model found a match for 43.8 additional buyers per 1,000 **within the 1–7 day group**. Its contribution was 11.12 per 1,000 **across all buyers**. The repeat-share calculation uses each method's total displayed slots. The [code](../../src/decomposition.py) checks the sums before rounding. The largest absolute discrepancy across all weeks, metrics and comparisons was below 6 × 10⁻¹⁷.

## Where coverage fell

The 31–90 day group had the largest coverage gap within a group, from 42.03% with B1 to 14.86% with H. Its share of the overall gap was 9.41 percentage points under the allocation below. This is a useful group to inspect for concentration in recommendations.

A product can appear in several groups. We count each article added to or lost from the weekly top-12 union once and divide its contribution equally among the groups showing it on the relevant side. An article that moves between groups but remains visible has zero net impact. The table compares H with B1. Contributions and totals are in percentage points of the weekly catalog.

| Week starting | Added | Lost | 1–7 days | 8–30 days | 31–90 days | Total |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Aug 26 | 66 | 9,942 | -5.223 | -8.824 | -9.389 | -23.436 |
| Sep 02 | 84 | 10,330 | -5.662 | -9.069 | -9.460 | -24.190 |
| Sep 09 | 109 | 9,951 | -5.352 | -8.360 | -9.393 | -23.105 |

## Checks and reproducibility

- The [Day 14 comparison](../day-14/comparison.md) fixed the winning configuration and all three routes before the refit. The reduced model served only as a diagnostic. We applied the [policy rules](../../src/protocol.py) to the actual combined lists. The reserved September 16–22 week stayed closed.
- The same 83,583 mixed buyer–week groups supplied 16,716,600 rows and 122,400 positives across four training weeks. LightGBM 4.6.0 fit 80 trees on a Tesla T4 with training cutoff 200 and seed 42. The refit took 277.26 seconds. The full run took 765.44 seconds.
- All 168,996 validation buyer–weeks were scored. The 99,284 with no B2 match scored zero for B2 and both rankers. CUDA independently verified AP, hit and recall for 1,013,976 buyer–method pairs, counting H separately. Replayed B0, B1, B2 and L3 matched Day 14 overall and by recency.
- [Aggregate results](ablation.json) · [Refit and routing](../../src/day15.py) · [Tests](../../tests/test_day15.py) · [Reproduce on Kaggle](../reproduction.md#reproduce-day-15-on-kaggle)
