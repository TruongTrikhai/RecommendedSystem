# Day 16 · Which recommendation policy would we test?

**Keep Test closed and investigate catalog coverage.** We chose L3 for every recency group in policy H. On Validation it matched a purchase for about 65 more buyers per 1,000 than B0, the shared bestseller list. Its top 12 covered too little of the catalog to meet the agreed threshold. The [frozen decision](../../frozen.json) records both the winner and the failed check.

## Why this policy?

We gave each validation week the same weight. The table shows MAP@12. Selection used full precision.

| Week starting in 2020 | Buyers | B0 | B1 | B2 | L3 and H |
| --- | ---: | ---: | ---: | ---: | ---: |
| Aug 26 | 59,580 | 0.007119 | 0.024036 | 0.024570 | **0.028043** |
| Sep 2 | 56,032 | 0.007078 | 0.028046 | 0.028729 | **0.032684** |
| Sep 9 | 53,384 | 0.006681 | 0.030923 | 0.031776 | **0.036130** |
| Mean | | 0.006959 | 0.027668 | 0.028358 | **0.032286** |

1. **Candidate pool.** [C3 gained 0.559 percentage points of Recall@200](../day-11/retrieval.md) over B2, below the required one point. Keep B2 and its limit of 200 distinct articles.
2. **Ordering.** [L3 led the LambdaRank trials](../day-14/comparison.md) with mean MAP@12 of 0.032286, ahead of L1 at 0.026697 and L2 at 0.017604. L3 beat both rules B1 and B2. Relative to B2, reordering improved MAP@12 by 13.85% at identical Recall@200. Exact ties favor the earlier trial, then the simpler method in the order B1, B2, L. The [Day 15 ablation](../day-15/ablation.md) was diagnostic and ineligible for selection.
3. **Routing.** Use B0 in any group losing more than 0.5 percentage points of mean HitRate@12 against B0. L3 gained 19.65 points for buyers last active 1–7 days ago, 3.34 for 8–30 days and 0.65 for 31–90 days. No group required fallback. Overall HitRate@12 rose from 6.13% to 12.60%.

## Why stop here?

Each week we count distinct articles in buyers' top 12 and divide by distinct articles purchased in the preceding 90 days. H covered **40.94%** on average. B1 covered **64.52%**. The ratio of these means was **63.46%**, below the 95% minimum. H needed 61.30% absolute coverage and fell short by **20.35 percentage points**, calculated before rounding. The largest gap was among buyers last active 31–90 days ago. [See the group breakdown](../day-15/ablation.md).

The team would need to understand why the lists concentrate on fewer articles before spending the reserved week. The three weeks used for selection cannot independently confirm the gains. Offline matches measure predictive accuracy. Only a randomized experiment can establish incremental sales.

## What is frozen?

- **Primary comparison.** H minus B0 over September 16–22, 2020, at most once and only if permitted. Use the 90 days from June 18 through September 15 for history. Keep the original 80-tree L3 and refresh history at the cutoff. Use the original B2 order to break score ties. Compare L with B2 separately to isolate ordering. Secondary results cannot change the choice.
- **Population.** Determine eligibility and recency before the cutoff. Require a purchase on at least one history day. Score every eligible buyer with a purchase in the following week, including buyers with zero matches. Count each purchased article once, including articles outside the candidate pool. Use the full eligible population for purchase rates.
- **Uncertainty.** Compute H minus B0 within each buyer for AP@12 and Hit@12. Report both means and two-sided 95% percentile intervals. Sort buyer IDs, then sample as many buyers as observed, with replacement, 2,000 times using Python's `random.Random(42).choices`. Reuse each draw for both metrics. Interpolate the 2.5th and 97.5th percentiles linearly. [Paired interval implementation](../../src/metrics.py)
- **Decision.** After passing validation checks, an A/B proposal requires a positive lower bound for ΔMAP, a lower bound of at least +1 percentage point for ΔHitRate, at least two validation MAP wins and no Test group losing over 0.5 points of HitRate. Keep B0 if either upper bound is negative. Otherwise investigate. The group rule, H and the one-point lower bound were [added after observing Validation](../day-01/brief.md#decision-protocol). These thresholds are project assumptions.

## Verification

The private GPU notebook used only the Day 12 and Day 14 outputs. LightGBM scored validation features on CPU. A Tesla T4 sorted the scores with stable ties. For each week, buyer counts, top-12 slots, unique articles shown and repeat slots agreed with Day 14 across **168,996 buyer–weeks** and **2,027,952 slots**. These aggregate checks cannot establish equality of every individual list. The [model record](model_identity.json) gives the SHA-256 of the exact private file. No refit or Test scoring took place.

Run `python -m src.day16` to rebuild the decision in memory from the public evidence and verify the recorded inputs. The [verifier](../../src/day16.py) checks text after normalizing line endings and hashes private model bytes exactly when supplied. The Git commit preserves the decision for review. `python -m src.day16 --require-test-ready` exits with code 1 for `catalog_coverage`. Any future Test runner must check readiness before reading reserved data. [Reproduction instructions](../reproduction.md#verify-day-16)
