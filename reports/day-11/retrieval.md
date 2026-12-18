# Should product variants and age-group bestsellers replace part of B2?

**Keep B2 for the ranking experiment.** C3 improved Recall@200 in all three validation weeks. The average gain was **0.559 percentage points**, short of the one-point minimum in the [decision protocol](../day-01/brief.md#decision-protocol). C3 needed at least 22.6745% recall on average and reached 22.2335%. The decision uses unrounded weekly scores.

![Recall gains of 0.482, 0.526 and 0.669 percentage points. C3 recovered 13,963 purchased items and displaced 12,411.](recall.png)

## Validation with the same 200 slots

| Week starting | Buyer–weeks | B2 | C3 | C3 − B2 (pp) |
| --- | ---: | ---: | ---: | ---: |
| Aug 26 | 59,580 | 21.3257% | 21.8078% | +0.4821 |
| Sep 02 | 56,032 | 22.4027% | 22.9286% | +0.5259 |
| Sep 09 | 53,384 | 21.2951% | 21.9640% | +0.6689 |
| **All weeks** | 168,996 | 21.6745% | 22.2335% | +0.5590 |

Each buyer contributes the fraction of their distinct purchases found among the 200 candidates. Purchases outside the historical catalog remain in the denominator. Buyers with no matches contribute zero. We average over buyers within a week and give each week equal weight. Counts sum across weeks. A customer can qualify in more than one week.

Both pools supplied exactly 200 unique articles per buyer. C3 replaced at most 40 items at the end of B2. The first 12 positions therefore stayed identical, so MAP@12 (0.028358) and HitRate@12 (10.44%) were unchanged. These results measure retrieval. A learned ranker would need to move relevant items into the visible positions to improve top-12 performance.

## Which source recovered missed purchases?

| Week starting | Variants | Age | Total gained | Lost | Net |
| --- | ---: | ---: | ---: | ---: | ---: |
| Aug 26 | 587 | 4,245 | 4,832 | 4,337 | +495 |
| Sep 02 | 466 | 4,025 | 4,491 | 4,156 | +335 |
| Sep 09 | 606 | 4,034 | 4,640 | 3,918 | +722 |
| **Total** | 1,659 | 12,304 | 13,963 | 12,411 | +1,552 |

Each match is one distinct buyer–week–article purchase. Both lists found 90,448 matches and both missed 417,557. Of 534,379 purchases, C3 gained 13,963 and lost 12,411, for **1,552 net additional matches**. Item counts give more weight to buyers with larger baskets than the per-buyer recall measure.

Age-group bestsellers supplied 88.1% of the recovered purchases and occupied 5,893,227 new slots. Variants occupied 673,886. Per 1,000 new slots, variants recovered **2.46** purchases and age-group bestsellers **2.09**. Variants receive first credit for overlaps. These numbers describe the chosen allocation and cannot isolate either source's contribution if used alone.

### By recency

| Last purchase | Buyer–weeks | B2 | C3 | Δ Recall (pp) | Net items |
| --- | ---: | ---: | ---: | ---: | ---: |
| 1–7 days | 42,770 | 29.5562% | 30.4386% | +0.8824 | +663 |
| 8–30 days | 62,236 | 19.9763% | 20.5011% | +0.5248 | +508 |
| 31–90 days | 63,990 | 18.0154% | 18.3927% | +0.3773 | +381 |

The largest recall gain was among buyers whose previous purchase was within seven days. For the 31–90 day group, retrieval improved by 0.377 points, but its unchanged top 12 leaves the [existing HitRate shortfall](../day-09/copurchases.md#replaying-the-fallback) unresolved.

## How the quotas were chosen

The [training loop](../../src/day11.py) compared three pairs of maximum additions on 226,537 buyer–weeks. The first entry in the [grid](../../config.toml) would win an exact tie. The setting with **5 variants and 35 age-group bestsellers** had the highest Recall@200 in every training week. We fixed it before running the three C3 validation comparisons. Earlier baseline analyses had already used these validation weeks.

| Variants | Age | Jul 29 | Aug 05 | Aug 12 | Aug 19 | Mean Recall@200 |
| ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 5 | 10 | 17.5259% | 19.1855% | 18.1169% | 19.5407% | 18.5922% |
| 15 | 10 | 17.5125% | 19.0666% | 18.0485% | 19.4892% | 18.5292% |
| 5 | 35 | 17.7712% | 19.3180% | 18.3083% | 19.9206% | **18.8295%** |

1. Rebuild [B2](../day-09/copurchases.md) at each cutoff using the preceding 90 days. Use the full historical population for candidate sources. Only the eligible buyers' lists need to be materialized for offline evaluation. Look up their purchased article IDs after generating the sources.
2. For up to five recent purchases, look for [siblings with the same product code](../../sql/06_product_variants.sql) sold in the preceding 90 days. Order siblings by distinct shoppers in the last seven days, then 90 days, then ascending article ID. Visit purchase histories one sibling per seed per round.
3. Rank [seven-day bestsellers by age group](../../sql/05_age_popularity.sql) by distinct buyers, breaking ties by ascending article ID. The age bands are under 25, 25–34, 35–44, 45–54 and 55+. **Age is a static snapshot.** The historical age at each cutoff is unknown. For 573 validation buyer–weeks with missing age, leave the age slots with B2 and keep the buyer in the evaluation.
4. [Merge the sources](../../src/expanded.py) in variant-first order. Skip any candidate already present anywhere in B2 or already chosen by C3. Protect B2's repeat-purchase prefix, retain its highest remaining ranks and append the new items. Unfilled quotas stay with B2.

## Verification and next step

DuckDB and Python built the pools on Kaggle. PyTorch on a Tesla T4 independently verified 337,992 buyer–method score sets for AP@12, Hit@12 and Recall@200 across validation. B2 reproduced the [Day 9 results](../day-09/copurchases.json) in every week and recency group. [Tests](../../tests/test_day11.py) check date boundaries, future-event changes, missing ages, source overlaps and purchase counts.

Use the original B2 order as the rule baseline for LambdaRank. Build the same pool for four training and three validation weeks. Keep the reserved September 16–22 week closed. Offline recall cannot establish a change in conversion or revenue.

[Aggregate results](retrieval.json) · [Kaggle notebook builder](../../scripts/build_day11_notebook.py) · [Run instructions](../reproduction.md#reproduce-day-11-on-kaggle)
