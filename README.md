# Should every shopper see the same 12 bestsellers?

**Keep bestsellers as the default and run a 50/50 A/B test of personalized picks** for signed-in shoppers who bought in the past 90 days.

[3-minute walkthrough](reports/day-30/walkthrough.md) · [Decision memo](reports/decision_memo.md) · [Cohort SQL](sql/01_customer_week.sql) · [Model comparison](reports/offline.md) · [A/B design](reports/experiment_design.md) · [Run the demo](#run-the-synthetic-demo)

## H&M offline results · September 16–22, 2020

Of 534,006 eligible customers, 50,517 bought again that week. A match means at least one purchase appeared in the predicted top 12.

| Held-out week | Bestsellers (B0) | Personalized (R2) | Gain (paired 95% CI) |
| --- | ---: | ---: | ---: |
| Buyers with a match (HitRate@12) | 3,328 (6.59%) | 6,886 (13.63%) | +7.04 pp (+6.70 to +7.35) |
| Ranking quality (MAP@12) | 0.00933 | 0.03621 | +0.02688 (+0.02551 to +0.02816) |

R2 matched **70.4 more buyers per 1,000**. Buyers active in the prior 30 days accounted for 3,547 of 3,558 net additional matches.

The homepage is hypothetical. The [transactions](https://www.kaggle.com/competitions/h-and-m-personalized-fashion-recommendations/data) cannot tell us whether showing recommendations would increase conversion or revenue.

![The three validation weeks and one held-out week show how often personalized picks matched purchases, with the largest gain among recent shoppers.](reports/day-24/dashboard.png)

[Dashboard PDF](output/pdf/homepage-dashboard.pdf) · [One-page memo PDF](output/pdf/decision-memo.pdf) · [Held-out results and confidence intervals](reports/day-19/test.md)

## How the recommender works

1. **Define the population.** DuckDB processed [31,548,013 purchase rows](reports/day-02/data_quality.md) before the held-out week. Each weekly snapshot uses only the preceding 90 days. The [outcome query](sql/02_weekly_outcomes.sql) keeps nonbuyers for purchase rates. Ranking metrics count every eligible buyer, including those with zero candidate matches.
2. **Find 200 candidates.** Even for shoppers active in the prior seven days, [91.44% of items bought during training](notebooks/01_customer_behavior.ipynb) were absent from their own 90-day histories. B1 puts past purchases first and fills gaps with bestsellers. B2 mixes in [products bought together](sql/04_copurchases.sql).
3. **Rank the top 12.** [LightGBM LambdaRank](src/ranker.py) learned from four training weeks using [11 features](reports/day-12/candidate_week.md). The [first model](reports/day-13/lambdarank.md) lost to B2 on MAP@12 in all three validation weeks. On the same candidates, the [best configuration (L3)](reports/day-14/comparison.md) improved mean MAP@12 by 13.85% over B2.

**Why choose R2 over L3?** L3 retained only 63.46% of B1’s catalog coverage against a 95% minimum. R2 reserves up to two slots for less popular past purchases. It retained 98.37% of B1’s coverage on validation. In the held-out week it matched 243 fewer buyers than L3 and showed 10,078 more distinct items across all lists.

<details>
<summary>Compare all five methods on validation</summary>

Each of the three weeks counts equally. MAP rewards placing purchased items higher. Recall measures the share of purchased items retrieved. Coverage measures the share of the historical catalog shown across all buyers’ top 12 picks.

| Method | MAP@12 | HitRate@12 | Recall@200 | Catalog coverage |
| --- | ---: | ---: | ---: | ---: |
| B0 · Bestsellers | 0.00696 | 6.13% | 17.31% | 0.03% |
| B1 · Past purchases first | 0.02767 | 10.17% | 20.37% | 64.52% |
| B2 · Add co-purchases | 0.02836 | 10.44% | 21.67% | **64.91%** |
| L · LambdaRank on B2 (L3) | **0.03229** | **12.60%** | 21.67% | 40.94% |
| R2 · L3 with up to two protected slots | 0.03214 | 12.24% | 21.67% | 63.47% |

We compared three protection rules on the same validation weeks, which can make the selected result optimistic. We [recorded the change](reports/day-19/decision.md) and [locked R2](frozen-r2.json) before scoring the held-out week once. The paired intervals above use 2,000 bootstrap samples of buyers within that week. They do not capture seasonal variation.

</details>

**How much did the model add?** Compared with [B2 on the same candidates](reports/offline.md#what-did-personalization-add), R2 matched 19.1 more buyers per 1,000 in the held-out week. For 29,028 of 43,631 misses, none of the buyer’s purchases reached the ranker. The [error analysis](reports/day-20/analysis.md) points to retrieval as the next place to improve.

## Proposed homepage experiment

Randomize accounts at their first eligible homepage visit. Compare the seven-day purchase rate across **all assigned customers**, including anyone who never saw the list. The [experiment SQL](sql/09_experiment_cohort.sql) shows how to count them. Monitor the 31–90 day group separately. Its offline gain was just 11 net matches among 18,431 buyers.

The [proposed minimum gain](reports/experiment_design.md#what-would-justify-rollout) is **5 additional buyers per 1,000 assigned customers**. At an assumed 5% baseline and 2,000 new assignments a day, detecting this 0.50 percentage point increase at 80% power would take [31,234 customers per arm and about 39 days](reports/experiment_design.md#sample-size-and-duration). The [A/B study is a simulation](reports/experiment_design.md#simulation-results). No live experiment has run.

## Run the synthetic demo

From the repository root with uv, run the full CPU pipeline on fictional transactions. No H&M download, Kaggle account or GPU is required.

```sh
uv run --isolated --python 3.12 --with-requirements requirements.txt python -m src.demo
```

With a Python 3.12 virtual environment, install `requirements.txt` once using `python -m pip install -r requirements.txt`, then run `python -m src.demo`. The [demo](src/demo.py) trains a fresh model and prints the five-method comparison. B2, L3 and R2 should have identical Recall@200 because they reorder the same candidates.

[Reproduction guide](reports/reproduction.md) · [Clean clone and Validation checks](reports/day-29/reproducibility.md) · [Leakage audit](reports/day-18/audit.md) · [Saved test metrics](reports/day-19/metrics.json) · [Demo tests](tests/test_day27.py)

<details>
<summary>Verify the published results locally</summary>

Run `python -m src.day29` to check the three validation weeks, the published Markdown and the saved R2 evaluation. The command needs only the core dependencies and public files.

### Replay Day 17 on Validation

Run `python -m src.validation_report` to check the original L3 replay against the three published validation weeks. This replay predates the R2 amendment. The [full replay instructions](reports/reproduction.md#replay-day-17-on-validation) explain which private inputs are needed to rebuild the scores.

For the final R2 policy, run `python -m src.holdout_report` and `python -m src.error_report`. Both verify saved aggregates without scoring the reserved week again.

</details>
