# Who benefits from putting past purchases first?

**Keep B1 as the reference for catalog coverage.** It beat seven-day bestsellers (B0) on MAP@12 in all three validation weeks. The gain was concentrated among recent buyers. For shoppers whose last purchase was 31–90 days earlier, B1 matched fewer buyers in every week. Its mean shortfall of 0.95 percentage points exceeds the 0.5-point limit added [after validation](../day-01/brief.md#decision-protocol). If B1 wins model selection, this group will receive B0.

![Compared with bestsellers, B1 matched 155.8 more buyers per 1,000 in the 1–7 day group, 12.0 more in the 8–30 day group and 9.5 fewer in the 31–90 day group.](hit_rate.png)

## Three weeks of validation

From August 26 through September 15, 2020, **168,996 of 1,612,895 eligible customer–weeks** included a purchase. These buyer–weeks contained 534,379 distinct customer–article pairs counted within week. A shopper can contribute once per week and can change groups.

| Measure | B0 | B1 | B1 minus B0 |
| --- | ---: | ---: | ---: |
| MAP@12 | 0.00696 | 0.02767 | +0.02071 |
| HitRate@12 | 6.13% | 10.17% | +4.04 pp |
| Recall@200 | 17.31% | 20.37% | +3.06 pp |
| Catalog coverage at 12 | 0.03% | 64.52% | +64.49 pp |
| Display slots occupied by previously purchased items | 0.59% | 62.04% | +61.45 pp |

Each week has equal weight. MAP@12 rewards placing purchased items near the top. HitRate@12 counts buyers with any match. The difference corresponds to **40.4 additional buyers with a match per 1,000** in an average validation week. The transaction data cannot establish whether showing either list would cause a purchase.

## Weekly results

| Week starting | Buyers | B0 MAP@12 | B1 MAP@12 | Δ MAP | B0 HitRate@12 | B1 HitRate@12 | Δ hit (pp) |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 2020-08-26 | 59,580 | 0.00712 | 0.02404 | +0.01692 | 5.88% | 9.26% | +3.39 |
| 2020-09-02 | 56,032 | 0.00708 | 0.02805 | +0.02097 | 6.59% | 10.43% | +3.84 |
| 2020-09-09 | 53,384 | 0.00668 | 0.03092 | +0.02424 | 5.91% | 10.82% | +4.91 |

All differences use unrounded B1 minus B0 values. Rate differences are in percentage points (pp).

## Where the overall gain comes from

| Week starting | Days since purchase | Buyers | B0 MAP@12 | B1 MAP@12 | Δ MAP | B0 HitRate@12 | B1 HitRate@12 | Δ hit (pp) |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 2020-08-26 | 1–7 | 14,096 | 0.00782 | 0.06809 | +0.06028 | 5.84% | 19.98% | +14.14 |
| 2020-08-26 | 8–30 | 22,417 | 0.00709 | 0.01389 | +0.00679 | 6.00% | 6.96% | +0.95 |
| 2020-08-26 | 31–90 | 23,067 | 0.00672 | 0.00698 | +0.00026 | 5.78% | 4.96% | −0.82 |
| 2020-09-02 | 1–7 | 14,716 | 0.00688 | 0.07611 | +0.06922 | 6.45% | 21.67% | +15.22 |
| 2020-09-02 | 8–30 | 20,266 | 0.00772 | 0.01550 | +0.00779 | 6.80% | 7.52% | +0.72 |
| 2020-09-02 | 31–90 | 21,050 | 0.00660 | 0.00652 | −0.00008 | 6.50% | 5.38% | −1.12 |
| 2020-09-09 | 1–7 | 13,958 | 0.00697 | 0.08221 | +0.07524 | 5.64% | 23.00% | +17.37 |
| 2020-09-09 | 8–30 | 19,553 | 0.00699 | 0.01818 | +0.01118 | 5.79% | 7.73% | +1.94 |
| 2020-09-09 | 31–90 | 19,873 | 0.00617 | 0.00744 | +0.00127 | 6.21% | 5.29% | −0.92 |

The paired counts below show exactly who gained or lost a match. Each buyer–week counts once. Buyers matched by both lists or by neither list contribute zero to the net change.

| Last purchase | Buyer–weeks | Only B1 matched | Only B0 matched | Net change |
| --- | ---: | ---: | ---: | ---: |
| 1–7 days | 42,770 | 8,046 | 1,389 | +6,657 |
| 8–30 days | 62,236 | 3,177 | 2,438 | +739 |
| 31–90 days | 63,990 | 1,279 | 1,887 | −608 |
| **All** | **168,996** | **12,502** | **5,714** | **+6,788** |

In the 31–90 day group, mean MAP@12 rose by just 0.00049 while HitRate@12 fell by 0.95 pp. A list can rank some correct items higher while matching fewer buyers. This exploratory finding motivated the [group checks](../day-01/brief.md#decision-protocol). The primary reserved comparison remains H versus B0 overall.

**Next comparison.** B1 found only 20.37% of each buyer's purchases on average within 200 candidates. Test whether adding items bought together on the same day (B2) improves retrieval at the same 200-item limit. Count both new matches and matches displaced by those additions, especially for the 31–90 day group.

## How to audit the comparison

- [B0 and B1](../../src/baselines.py) use only the 90 days before each cutoff. B0 orders articles by distinct buyers in the last seven days. B1 starts with each shopper's unique purchases, most recent first, then fills from B0 without duplicates. Both break ties by ascending article ID. Both use up to 200 candidates and display the first 12.
- The [validation run](../../src/day08.py) builds both lists before loading the week's labels. It checks each shopper's eligibility, recency and label count against Day 4. The [evaluator](../../src/metrics.py) keeps zero-hit buyers and purchases outside the historical catalog in its denominators.
- DuckDB and Python built the rankings. A Tesla T4 [recomputed](../../src/gpu_metrics.py) AP, hit and recall for both lists on every scored buyer–week. All 337,992 comparisons matched within an absolute tolerance of 10⁻¹². The reserved September 16–22 week remains closed.
- [Aggregate results](validation.json) · [Tests](../../tests/test_day08.py) · [Reproduction instructions](../reproduction.md#reproduce-day-8-on-kaggle)
