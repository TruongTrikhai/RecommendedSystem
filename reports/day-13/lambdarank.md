# Does LambdaRank improve the order of the same 200 products?

**Keep B2 as the benchmark.** The first LambdaRank configuration scored lower on MAP@12 in all three validation weeks. Mean MAP@12 fell from **0.028358 to 0.026697** (−5.86% relative). Reranking helped buyers who had shopped in the past week, but both older groups lost matches. The direction held in every week for each group.

## Same candidates, different order

| Week starting | B2 MAP@12 | L MAP@12 | L − B2 | B2 HitRate@12 | L HitRate@12 | Both Recall@200 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Aug 26 | 0.024570 | 0.023346 | −0.001224 | 9.54% | 9.47% | 21.3257% |
| Sep 02 | 0.028729 | 0.027626 | −0.001104 | 10.64% | 10.68% | 22.4027% |
| Sep 09 | 0.031776 | 0.029119 | −0.002657 | 11.14% | 10.82% | 21.2951% |
| **Weekly mean** | **0.028358** | **0.026697** | **−0.001662** | **10.44%** | **10.32%** | **21.6745%** |

Each week has equal weight. Differences use unrounded values. On September 2, LambdaRank gave 22 more buyers at least one match in the first 12 slots. MAP@12 still fell. HitRate credits any match once, while average precision also rewards placing purchased items earlier and finding multiple purchases.

## Who gained or lost a match?

![LambdaRank's net change per 1,000 buyers was +19.9 for 1–7 days, −6.4 for 8–30 days and −10.2 for 31–90 days.](paired_hits.png)

| Last purchase | Buyer–weeks | Δ MAP@12 | B2 HitRate@12 | L HitRate@12 | Net buyers with a hit per 1,000 |
| --- | ---: | ---: | ---: | ---: | ---: |
| 1–7 days | 42,770 | +0.003572 | 22.74% | 24.73% | +19.9 |
| 8–30 days | 62,236 | −0.003324 | 7.73% | 7.09% | −6.4 |
| 31–90 days | 63,990 | −0.003563 | 4.79% | 3.77% | −10.2 |
| **All buyers** | **168,996** | **−0.001662** | **10.44%** | **10.32%** | **−1.2** |

Across all weeks, 5,357 buyer–weeks had a hit only with LambdaRank and 5,546 only with B2. The net loss was 189 buyer–weeks. The chart averages weekly rates, so dividing pooled counts by 168,996 gives a slightly different result. A shopper can contribute to several weeks.

Mean weekly catalog coverage fell from **64.91% to 39.46%**. The share of top-12 slots occupied by items the buyer had purchased in the previous 90 days fell from **62.04% to 19.72%**. The model showed fewer repeats while concentrating recommendations on a smaller part of the catalog. These observations motivate testing the role of repeat-purchase features. They do not establish a cause or show how sales would change.

## Training and checks

- **One fixed configuration.** The [ranker](../../src/ranker.py) used the [11 historical features](../day-12/candidate_week.md#feature-definitions), binary relevance and one group per customer and week. Of 226,537 training groups, 142,954 had no matching candidate and supplied no positive–negative pair. All 83,583 mixed groups contributed their complete lists, totaling 16,716,600 rows with 122,400 positives. No negative sampling was used.
- **Training budget.** LightGBM 4.6.0 fit 80 trees with learning rate 0.05, up to 31 leaves, `min_data_in_leaf=250`, `max_bin=63`, LambdaRank truncation level 15 and seed 42. The [configuration](../../config.toml) was fixed before fitting. This run counts as the first of at most three configurations.
- **Scoring.** The [evaluator](../../src/day13.py) reloaded the private model and sorted scores descending, retaining B2 order for ties. It verified identical candidate sets and recall for every buyer. AP@12 divides by the smaller of 12 and the full count of distinct purchases from [Day 4](../day-04/weekly_outcomes.md), including items beyond the candidate pool. All 99,284 buyer–weeks without a match scored zero for both methods.
- **Leakage checks.** Validation predictions read no target column. The [tests](../../tests/test_day13.py) add transactions to the label week, regenerate the partitions and confirm identical features and predictions under a fixed model. The reserved September 16–22 week remains closed.
- **Compute.** DuckDB and NumPy loaded training groups in 49.67 seconds. LightGBM used its GPU learner on Kaggle with double precision and trained in 109.34 seconds. PyTorch on the Tesla T4 sorted predictions and independently verified AP, hit and recall for 337,992 buyer–method pairs. The three validation runs took 68.53, 61.69 and 60.58 seconds including checks.

The comparison isolates ordering within B2. Final model selection and the recency fallback follow the [decision protocol](../day-01/brief.md#decision-protocol) after the remaining validation comparisons.

[Aggregate results](ranker_audit.json) · [Notebook builder](../../scripts/build_day13_notebook.py) · [Reproduction instructions](../reproduction.md#reproduce-day-13-on-kaggle)
