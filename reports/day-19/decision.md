# Day 19 · Pre-Test amendment for catalog coverage

**Use R2 for the single reserved comparison against B0.** R2 protects up to two previously purchased articles in the top 12. It has the smallest slot budget that met the coverage floor and the highest mean MAP@12 among the passing alternatives. The change costs about 3.6 top-12 matches per 1,000 buyers relative to unmodified L3 on Validation.

## What changed before Test?

The [original decision](../../frozen.json) assigned L3 to every group and failed coverage. The [original gate](original_gate.json) records zero evaluations at that point. After seeing this failure we investigated three post-ranking rules on the same validation weeks. The choice to try these rules and the selection of R2 are **post-validation amendments**. These results cannot independently confirm the new policy.

The [R2 decision](../../frozen-r2.json) preserves the original model file, candidate pool, dates, cohort, scoring functions, inference and thresholds. In the exploratory table H denotes the original L3 policy. In the reserved comparison H denotes **R2 in every recency group**. L always denotes unmodified L3. Only H minus B0 is primary. L minus B2 remains secondary.

![Coverage relative to B1 with MAP and HitRate for the original policy and three slot budgets](coverage.png)

## How the rule works

Start from the full L3 ordering of the same B2 candidates. Among the buyer's 12 most recent distinct purchases, protect up to one, two or four articles with the fewest distinct buyers in the previous 90 days. Ties favor more recent purchases, then ascending article ID. Fill the remaining positions with the highest ranked candidates. Preserve L3 order within the displayed group and within the remaining pool.

| Policy | MAP@12 | HitRate@12 | Catalog coverage | Coverage relative to B1 | Repeat share |
| --- | ---: | ---: | ---: | ---: | ---: |
| Original H · L3 | 0.032286 | 12.60% | 40.94% | 63.46% | 28.84% |
| R1 | 0.032219 | 12.41% | 60.32% | 93.49% | 33.07% |
| **R2** | **0.032142** | **12.24%** | **63.47%** | **98.37%** | **36.83%** |
| R4 | 0.031967 | 11.89% | 64.54% | 100.03% | 43.44% |

Every row uses 168,996 eligible buyer–weeks and equal weekly weights. Recall@200 stayed at 21.67%. The ratio divides mean weekly coverage by B1's 64.52%. The floor of 95% requires 61.30% absolute coverage. R1 missed it. R4 reached slightly more of the catalog than B1 but displaced more correct recommendations than R2.

| Validation start | R2 MAP@12 | B0 MAP@12 | R2 HitRate@12 | R2 coverage / B1 | Gained hits vs L3 | Lost hits vs L3 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Aug 26 | 0.027921 | 0.007119 | 11.22% | 98.55% | 110 | 280 |
| Sep 2 | 0.032531 | 0.007078 | 12.27% | 98.14% | 102 | 326 |
| Sep 9 | 0.035974 | 0.006681 | 13.22% | 98.44% | 90 | 307 |

R2 changed the displayed set for 122,268 buyer–weeks. It gained 302 hits and lost 913, a net loss of 611 against L3. Mean MAP@12 fell 0.44% in relative terms. R2's mean HitRate@12 exceeded B0 by 19.37, 3.02 and 0.19 percentage points for the 1–7, 8–30 and 31–90 day groups. All passed the 0.5-point loss limit. The oldest group has the least margin.

## Reserved comparison

The [runner](../../src/day19.py) verifies both decisions and the private weights before reading reserved outcomes. Score September 16–22 once. Retain missed buyers and out-of-pool purchases. Apply the [existing decision criteria](../day-01/brief.md#decision-protocol) to paired 95% intervals from 2,000 buyer resamples with seed 42. Do not select another policy using Test. Store individual scores and review lists privately.

The [validation experiment](../../src/coverage_probe.py) took 367.45 seconds on Kaggle. LightGBM predicted on CPU. A Tesla T4 sorted scores and checked AP, hit and recall for 506,988 buyer–variant observations. [Aggregate validation results](coverage.json) · [Verification instructions](../reproduction.md#verify-the-day-19-decision)
