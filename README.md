# Should a fashion retailer personalize its 12 homepage picks?

[Read the one-page decision memo](reports/decision_memo.md) · [Print the memo (PDF)](output/pdf/decision-memo.pdf) · [View the product dashboard](output/pdf/homepage-dashboard.pdf) · [Run the synthetic demo](#run-the-synthetic-demo)

**Test personalized picks (R2) against shared bestsellers (B0) for signed-in shoppers who bought in the past 90 days.** Keep bestsellers as the default while measuring whether personalization increases the seven-day purchase rate.

The homepage is a hypothetical product scenario. The [H&M purchase history](https://www.kaggle.com/competitions/h-and-m-personalized-fashion-recommendations/data) records what people bought. It cannot tell us whether showing a list changed their decision.

## Reserved week · September 16–22, 2020

Of 534,006 eligible customers, 50,517 bought again. Among those buyers, R2 matched at least one purchase for **70.4 more people per 1,000** than B0 (paired 95% interval from 67.0 to 73.5). The 31–90 day group gained only 11 net matches among 18,431 buyers. [See the evidence and limits](reports/offline.md).

![R2 matched 70.4 more buyers per 1,000 in the test week. Customers who bought within the prior 30 days accounted for 3,547 of 3,558 net matches.](reports/day-24/dashboard.png)

## Proposed homepage experiment

Randomly assign eligible accounts 50/50 to B0 or R2 at their first signed-in homepage visit. The proposed threshold is **5 additional buyers per 1,000 assigned customers** within seven days. Count everyone assigned, including customers who never see the list. Expansion also requires statistical evidence and acceptable load times and failure rates. [Review the proposed rules](reports/experiment_design.md#what-would-justify-rollout) and [events to collect](reports/day-21/events.md). No live experiment has run.

**How long would it take?** With an assumed 5% control purchase rate and 2,000 newly assigned customers per day in total, detecting a 0.50 percentage point increase with 80% power takes about **39 days**. The [three sample size scenarios](reports/experiment_design.md#sample-size-and-duration) include the last customer's seven-day follow-up.

**Simulation only.** Across 2,000 A/A tests, 4.90% flagged a difference by chance. Across 2,000 A/B tests with a true 0.50 percentage point gain, 80.10% detected a difference and 48.95% met the proposed purchase rule. [See why the two rates differ](reports/experiment_design.md#simulation-results).

## Why choose R2?

R2 protects up to two less popular past purchases in the 12 picks. In the reserved week, it matched 243 fewer buyers than unrestricted LambdaRank (L3) but covered 10,078 more distinct items across all lists. [Compare the alternatives](reports/offline.md#what-did-personalization-add) or [check the paired intervals against the decision thresholds](reports/day-19/holdout.png).

**Where did R2 miss?** For 29,028 of 43,631 misses, none of the buyer's purchases entered the 200 candidates. Yet for 1,794 of the 1,795 buyers matched only by bestsellers, the pool contained at least one purchase. See the [30-case review against the full population](reports/day-20/analysis.md) and [saved results](reports/day-19/metrics.json).

## Validation results

**LambdaRank won all three validation weeks on MAP@12, but missed the coverage target.** Reordering B2’s 200 candidates raised mean MAP@12 by **13.85%** and gave about **22 more buyers per 1,000** a top-12 match. The winning model, L3, retained only **63.46% of B1’s catalog coverage** against a 95% minimum. [See the weekly scores, training cutoffs and runtime](reports/day-14/comparison.md).

| Method | MAP@12 | HitRate@12 | Recall@200 | Catalog coverage |
| --- | ---: | ---: | ---: | ---: |
| B0 · Bestsellers | 0.00696 | 6.13% | 17.31% | 0.03% |
| B1 · Past purchases first | 0.02767 | 10.17% | 20.37% | 64.52% |
| B2 · Add co-purchases | 0.02836 | 10.44% | 21.67% | **64.91%** |
| L · LambdaRank on B2 (L3) | **0.03229** | **12.60%** | 21.67% | 40.94% |
| R2 · L3 with up to two protected slots | 0.03214 | 12.24% | 21.67% | 63.47% |

R2 was selected after comparing three protection rules on the same validation weeks. It retained 98.37% of B1's coverage. The [pre-Test amendment](reports/day-19/decision.md) documents the choice. The [reserved week](reports/day-19/test.md) was scored once.

**Removing repeat features made the coverage gap larger.** We retrained L3 without three features describing whether and when a buyer had bought a particular article. Mean MAP@12 fell by 28.96% and coverage fell to 32.26%. Buyers who had shopped in the previous week accounted for 76.58% of the MAP@12 gap between the two models. [See the ablation, group contributions and coverage breakdown](reports/day-15/ablation.md).

**The [original policy H](frozen.json) used L3 in all three recency groups.** L3 beat B0 on mean HitRate@12 in every group, so no fallback applied. The 31–90 day group saw the largest coverage drop, from 42.03% with B1 to 14.86% with H. [Day 16 records why this policy was blocked](reports/day-16/decision.md). The [Day 19 amendment](frozen-r2.json) subsequently defined H as R2 for the reserved comparison.

**How much did the gain vary by week?** The original H matched historical purchases for 56 to 77 more buyers per 1,000 than B0. The [Day 17 replay](reports/day-17/replay.md) rebuilds all three validation weeks from SQL, checks the results against Day 15 and reports paired 95% intervals for each week. These are offline matches. A randomized test would be needed to measure incremental purchases.

### What changed across experiments?

**Training cutoff.** The [first LambdaRank trial](reports/day-13/lambdarank.md) lost to B2 every week. We kept it as L1, tested two other training cutoffs and selected a single model by mean MAP@12. [Compare all three trials](reports/day-14/weekly_map.png).

**Candidate selection.** Adding product variants and age-group bestsellers (C3) improved mean Recall@200 to 22.23%. Its gain of 0.559 percentage points fell short of the one-point threshold. C3 recovered 13,963 purchases that B2 missed, but displaced 12,411 matches. [See why we kept B2](reports/day-11/retrieval.md).

**Co-purchases.** Adding same-day co-purchases raised Recall@200 from 20.37% to 21.67%. B2 recovered 13,201 purchases and displaced 8,682 at the same 200-item limit. The 31–90 day group lost 436 matches on balance. [Review the trade-off by week and recency](reports/day-09/copurchases.md).

**Earlier fallback experiment.** Using B0 for the 31–90 day group and B2 elsewhere raised HitRate@12 from 10.44% to 10.95%. The mixed lists retained 91.44% of B1's coverage. [See the exploratory replay](reports/day-09/copurchases.md#replaying-the-fallback).

**Independent check.** For September 9–15, a separate Python implementation reproduced all 1,612,668 ordered lists and 160,152 buyer–method score sets. That week, **25.88% of buyers** had no purchases in the previous 90 days and fell outside the personalized comparison. [Review the audit, denominators and memory use](reports/day-10/audit.md).

### Why look at recency?

In the [training weeks](reports/day-06/customer_behavior.md), even shoppers active in the prior seven days bought mostly different items. Of their distinct purchases per week, 91.44% were absent from their own 90-day history. The [behavior notebook](notebooks/01_customer_behavior.ipynb) explains the counts.

In [early validation](reports/day-08/baselines.md), showing past purchases first (B1) helped recent buyers but lost matches against B0 in the 31–90 day group every week. That finding motivated the separate recency checks for R2.

## Study progress

The daily reports record decisions at the time of each analysis. Days 1–18 precede the [R2 amendment](frozen-r2.json) and the [single reserved evaluation](reports/day-19/test.md).

**Study design.** The [decision brief](reports/day-01/brief.md), [configuration](config.toml), and [decision rules](src/protocol.py) document the initial design and the amendments made after observing validation scores. An A/B proposal requires a lower 95% confidence bound of at least +1 percentage point for the HitRate gain on Test, alongside the MAP and recency checks.

**Data preparation.** The [Day 2 audit](reports/day-02/data_quality.md) covers Parquet conversion, reference keys, missing values, repeated purchases, and separation of the reserved week.

**Customer history.** The [weekly SQL](sql/01_customer_week.sql) calculates purchase frequency and recency at each prediction date. The [Day 3 checks](reports/day-03/customer_week.md) cover eligibility, the 90-day boundary and independent GPU verification.

**Seven-day purchases.** The [Day 4 analysis](reports/day-04/weekly_outcomes.md) finds that 3.55% of purchased customer–item pairs across seven development weeks repeat an exact article from the previous 90 days. The [label query](sql/02_weekly_outcomes.sql) preserves customers who made no purchase.

**Customer segments.** Shoppers who last bought 1–7 days earlier accounted for 14.22% of eligible customer–weeks and 63.66% of repeat item labels. The [Day 5 report](reports/day-05/segments.md) compares all three groups by week and explains why a growing group can have more buyers even as its purchase rate falls.

**Ranking metrics.** The [weekly evaluator](src/metrics.py) scores any ordered list against the same eligible cohort and catalog. The [Day 7 hand calculation](reports/day-07/metrics.md) shows how reordering a fixed set of candidates can improve MAP@12 while HitRate@12 and Recall@200 stay unchanged. All ranking examples use synthetic purchases.

**Ranking features.** The [Day 12 report](reports/day-12/candidate_week.md) documents 11 features across 79,106,600 B2 candidates in 198 private Parquet files. For training, 83,583 buyer–weeks contain both purchased and unpurchased candidates. For scoring, keep every validation buyer–week, including the 99,284 with no match. Even perfect ordering of B2 would cap mean weekly HitRate@12 at **41.24%**.

**Why count missed buyers?** Dropping buyer–weeks with no purchase in the B2 pool would inflate L3's HitRate@12 from **12.60% to 30.57%** with exactly the same hits. The [Day 18 audit](reports/day-18/audit.md) traces the denominator back to transactions and checks whether isolating each 90-day history changes any model input or ranking.

## Run the synthetic demo

**From a fresh clone with uv**, run one command in the repository root. It sets up an isolated Python 3.12 environment and prints the comparison table. The first run needs access to download any missing packages.

```sh
uv run --isolated --python 3.12 --with-requirements requirements.txt python -m src.demo
```

**Using pip instead?** In a Python 3.12 virtual environment, install the dependencies once with `python -m pip install -r requirements.txt`. Then run the demo offline.

```sh
python -m src.demo
```

The [demo](src/demo.py) generates 10,860 fictional purchase rows. It needs no H&M files, Kaggle account, GPU or saved model. All generated data stays in a temporary directory that is removed on exit.

1. DuckDB builds [90-day histories](sql/01_customer_week.sql), [seven-day outcomes](sql/02_weekly_outcomes.sql) and [recency groups](sql/03_segments.sql). The exercise includes customers at both sides of the 90-day boundary.
2. [B2](src/copurchase.py) combines past purchases, bestsellers and co-purchases. The [ranker](src/ranker.py) learns from four weeks of synthetic purchases using the L3 settings. [R2](src/coverage_probe.py) protects up to two less popular past purchases.
3. The [evaluator](src/metrics.py) compares B0, B1, B2, L3 and R2 over three validation weeks. Each week has equal weight. Of 4,102 eligible customer–weeks, 1,098 include a purchase and count toward ranking quality, even when every purchased item is missing from the candidates.

**What to look for.** B2, L3 and R2 should have the same Recall@200 because they rank the same candidates. Their MAP@12 and catalog coverage can change as different items reach the top 12. These synthetic scores illustrate how the pipeline works. The [H&M results](reports/offline.md) come from a separate evaluation.

### Other examples and checks

With the dependencies installed, run individual examples or the test suite. The [demo tests](tests/test_day27.py) independently count eligible shoppers and buyers from the generated purchases.

```sh
python -m src.day01
python -m src.day07
python -m src.day21
python -m src.day22
python -m src.day23
python -m src.day24
python -m unittest discover -s tests -v
```

The Day 1 example prints the prediction windows and scores two lists for five synthetic shoppers. Both lists match a purchase for two of the three buyers. One ranks the correct items earlier. The [worked example](reports/day-01/brief.md#worked-example) shows why MAP@12 changes while HitRate@12 stays the same.

The Day 7 example moves one purchased item from rank 13 to rank 2 for a single shopper. It prints the before-and-after ranking metrics, catalog coverage and share of recommendations that repeat a past purchase. Both examples run with the Python standard library.

The [Day 21 example](src/day21.py) loads [synthetic events](sql/08_experiment_events.sql) into DuckDB. Both arms have two buyers out of four assigned customers. The [cohort query](sql/09_experiment_cohort.sql) shows how counting only viewers would give the wrong answer. Run `python -m unittest tests.test_day21 -v` to check the time boundaries and data quality rules.

The [Day 22 calculator](src/day22.py) uses the standard library. Run `python -m src.day22 --baseline 0.05 --daily-assignments 1000` to explore a different daily traffic assumption. To redraw the [power curves](reports/day-22/power.png), install `requirements-eda.txt` and run `python -m src.power_plot`.

The [Day 23 simulation](src/day23.py) uses NumPy and seed 42 to reproduce the [binomial experiment summary](reports/day-23/simulation.json). Run `python -m src.simulation_plot` with `requirements-eda.txt` installed to redraw the [distribution of simulated gains](reports/day-23/simulation.png).

### Reproduce the product dashboard and decision memo

The [Day 24 checks](src/day24.py) use R2 from the [three validation weeks](reports/day-19/coverage.json) and H from the [reserved week](reports/day-19/metrics.json). The amendment gave H the meaning R2 on Test. Earlier H results used unprotected L3. Weekly gains count additional buyers with at least one match per 1,000 eligible buyers in that week. The 95% intervals apply to the reserved week only.

The [dashboard renderer](src/dashboard.py) creates one landscape A4 page and renders the same PDF for the GitHub preview. The [memo renderer](src/day25.py) typesets the [Markdown recommendation](reports/decision_memo.md) on one portrait A4 page. The checks use saved aggregates and leave the reserved evaluation untouched. Omit `--check` to regenerate either document.

```sh
python -m pip install -r requirements-dashboard.txt
python -m src.dashboard --check
python -m src.day25 --check
```

## Methods and evaluation calendar

| Method | What it tests |
| --- | --- |
| B0 · Popularity | How far can the same 12 bestsellers take us? Rank items by distinct buyers over the previous seven days. |
| B1 · Repeat purchases | Prioritize recently purchased items and fill remaining slots with bestsellers. |
| B2 · Co-purchases | Add items that other shoppers bought together on the same day. Keep up to 200 unique candidates. |
| C3 · Expanded pool | Add up to five variants sharing a product code and 35 seven-day bestsellers by age group. Four training weeks determined these limits. |
| L · Learned ranking | Reorder the selected B2 candidates with LightGBM LambdaRank. Compare against the rule on the identical pool. |
| R2 · Final policy | Keep up to two less popular past purchases in the top 12 and fill the other slots in L3 order. |

Promote C3 only with a mean Recall@200 gain of at least one percentage point over B2 and a strict gain in at least two of three validation weeks. Select B1, B2 or L by mean weekly MAP@12. Use B0 for any recency group losing more than 0.5 percentage points of HitRate@12 versus B0. Recompute the resulting policy H's overall scores and catalog coverage before freezing it. The primary reserved comparison is H versus B0.

Build features only from the preceding 90 days. Keep the full eligible population for purchase rates and historical aggregates. Store offline candidate rows only for eligible buyers and attach item labels after retrieval. A live recommender must score everyone eligible. The [Day 10 audit](reports/day-10/audit.md#memory-and-runtime) explains the different row counts.

| Stage | Week starts in 2020 | Purpose |
| --- | --- | --- |
| Training | Jul 29, Aug 5, Aug 12, Aug 19 | Fit LambdaRank on buyer–weeks with both label values. |
| Validation | Aug 26, Sep 2, Sep 9 | Compare configurations using equally weighted weeks. |
| Holdout | Sep 16 | Scored once through Sep 22 under the R2 amendment. Use saved results for review. |

## Data and compute

Local development and CI use synthetic fixtures. Full transaction processing and any GPU work belong on Kaggle. Access to the competition data requires accepting its rules. Keep customer records, credentials, and model artifacts out of Git.

### Reproduce Day 2 on Kaggle

Use a Kaggle account with access to the [competition](https://www.kaggle.com/competitions/h-and-m-personalized-fashion-recommendations/rules) and an authenticated Kaggle CLI. Replace `YOUR_USERNAME` below. Pushing again creates a new version of the same private notebook.

```sh
python -m pip install -r requirements-kaggle.txt
python scripts/build_day02_notebook.py --owner YOUR_USERNAME
kaggle kernels push -p artifacts/kaggle/day02 --accelerator NvidiaTeslaT4 -t 1800
kaggle kernels status YOUR_USERNAME/hm-personalization-day-02
```

The builder packages only the configuration and Python modules used for ingestion. The notebook attaches the three required competition CSVs, requests a T4 with internet disabled, uses CPU for DuckDB ingestion, and writes to `/kaggle/working/hm_day02/`. Keep the outputs private. Download just the audit with the following command.

```sh
kaggle kernels output YOUR_USERNAME/hm-personalization-day-02 -p artifacts/day02 --file-pattern 'quality[.]json$'
```

Use `development_transactions(db, output)` from [src/day02.py](src/day02.py) with a DuckDB connection and the prepared directory as a `Path`. The reader opens one named file and applies the configured cutoff. For initial EDA, restrict the result further to dates before August 26, 2020. Each prediction week's features must also exclude all rows on or after its start date.

### Reproduce Day 3 on Kaggle

Run from the repository root after the private Day 2 notebook has completed. The builder attaches that notebook's output from the same Kaggle account. Keep the inputs and results private.

```sh
python -m scripts.build_day03_notebook --owner YOUR_USERNAME
kaggle kernels push -p artifacts/kaggle/day03 --accelerator NvidiaTeslaT4 -t 1200
kaggle kernels status YOUR_USERNAME/hm-personalization-day-03
kaggle kernels output YOUR_USERNAME/hm-personalization-day-03 -p artifacts/v3/day03 --file-pattern 'weekly_audit[.]json$'
```

Wait for the run to complete before downloading the audit. The notebook uses DuckDB for SQL and requires CUDA for the [independent check](src/gpu_check.py). A missing GPU or any mismatch stops the run. The private output is `hm_day03/customer_week.parquet`. The September 16 snapshot contains only pre-cutoff features. Use the four training dates for initial behavioral analysis.

### Reproduce Day 4 on Kaggle

The private notebook attaches both earlier outputs. It reads only the development transactions and the customer history table. Keep those inputs and the two labeled Parquet tables private.

```sh
python -m scripts.build_day04_notebook --owner YOUR_USERNAME
kaggle kernels push -p artifacts/kaggle/day04 --accelerator NvidiaTeslaT4 -t 1200
kaggle kernels status YOUR_USERNAME/hm-personalization-day-04
```

After completion, download the aggregate audit.

```sh
kaggle kernels output YOUR_USERNAME/hm-personalization-day-04 -p artifacts/v3/day04 --file-pattern 'outcomes_audit[.]json$'
```

Use `hm_day04/weekly_outcomes.parquet` to count eligible shoppers and buyers. Use `hm_day04/weekly_items.parquet` for the purchased article IDs, including items that a future candidate generator might miss. Keep the seven-day outcomes out of model inputs.

### Reproduce Day 5 on Kaggle

Run after the private Day 4 notebook finishes. The [segment query](sql/03_segments.sql) reads the weekly outcomes. The [audit](src/day05.py) checks the weekly totals against the Day 4 JSON and requires an independent CUDA check on Kaggle.

```sh
python -m scripts.build_day05_notebook --owner YOUR_USERNAME
kaggle kernels push -p artifacts/kaggle/day05 --accelerator NvidiaTeslaT4 -t 1200
kaggle kernels status YOUR_USERNAME/hm-personalization-day-05
```

After completion, download the aggregate audit to review the 21 rows.

```sh
kaggle kernels output YOUR_USERNAME/hm-personalization-day-05 -p artifacts/v3/day05 --file-pattern 'segments_audit[.]json$'
```

The output `hm_day05/segments.parquet` contains one row per prediction date and recency group. Rates are fractions. Changes ending in `_pp` are percentage points. The first week has no previous-week comparison.

### Reproduce Day 6

Run from the repository root to rebuild both figures from the included aggregate counts and intervals. You can also run [01_customer_behavior.ipynb](notebooks/01_customer_behavior.ipynb) in the same Python environment. No Kaggle access is needed for either step.

```sh
python -m pip install -r requirements-eda.txt
python -m src.behavior_plots
```

To recompute the customer bootstrap, use the private Day 4 and Day 5 outputs on Kaggle. The GPU resamples customers across the four training weeks. Matplotlib renders the figures locally.

```sh
python -m scripts.build_day06_notebook --owner YOUR_USERNAME
kaggle kernels push -p artifacts/kaggle/day06 --accelerator NvidiaTeslaT4 -t 1200
kaggle kernels status YOUR_USERNAME/hm-personalization-day-06
```

After completion, download the aggregate results and compare them with the [public summary](reports/day-06/behavior_summary.json).

```sh
kaggle kernels output YOUR_USERNAME/hm-personalization-day-06 -p artifacts/v3/day06 --file-pattern 'behavior_summary[.]json$'
```

### Reproduce Day 8 on Kaggle

Use the private outputs of Days 2 and 4. The [baseline code](src/baselines.py) builds both lists from the development partition before reading any labels for that week. The [comparison](src/day08.py) accepts only validation dates. PyTorch on CUDA [checks each buyer's scores](src/gpu_metrics.py) against the Day 7 evaluator.

```sh
python -m scripts.build_day08_notebook --owner YOUR_USERNAME
kaggle kernels push -p artifacts/kaggle/day08 --accelerator NvidiaTeslaT4 -t 1200
kaggle kernels status YOUR_USERNAME/hm-personalization-day-08
```

After the run completes, download the aggregate report. Compare `artifacts/day08/hm_day08/validation.json` with the [published results](reports/day-08/validation.json). Rates are fractions. The `delta` fields give B1 minus B0.

```sh
kaggle kernels output YOUR_USERNAME/hm-personalization-day-08 -p artifacts/day08 --file-pattern 'validation[.]json$'
```

To redraw the chart locally from the included aggregate results, install `requirements-eda.txt` and run `python -m src.validation_plot`.

### Reproduce Day 9 on Kaggle

Use the same private Day 2 and Day 4 outputs as for Day 8. The [SQL query](sql/04_copurchases.sql) counts pairs of distinct articles bought by the same shopper on the same date. The [candidate generator](src/copurchase.py) combines these links with B1. Each validation week gets a fresh 90-day history.

```sh
python -m scripts.build_day09_notebook --owner YOUR_USERNAME
kaggle kernels push -p artifacts/kaggle/day09 --accelerator NvidiaTeslaT4 -t 1200
kaggle kernels status YOUR_USERNAME/hm-personalization-day-09
```

After completion, download the aggregate results. Compare `artifacts/v3/day09/hm_day09/copurchases.json` with the [published totals](reports/day-09/copurchases.json). The `only_B2` count tracks purchases recovered and `only_B1` tracks purchases displaced. Each customer–article pair counts once per week.

```sh
kaggle kernels output YOUR_USERNAME/hm-personalization-day-09 -p artifacts/v3/day09 --file-pattern 'copurchases[.]json$'
```

To redraw the gains and losses from the published aggregates, install `requirements-eda.txt` and run `python -m src.copurchase_plot`.

### Reproduce the Day 10 audit

The [Python reference](src/reference_week.py) reconstructs the last validation week from Day 2 development transactions. The [audit](src/day10.py) checks it against the original rankings, Day 4 labels and Day 7 scores. It also uses CUDA to count the purchased items unique to each candidate list, shared by both or missing from both.

```sh
python -m scripts.build_day10_notebook --owner YOUR_USERNAME
kaggle kernels push -p artifacts/kaggle/day10 --accelerator NvidiaTeslaT4 -t 1200
kaggle kernels status YOUR_USERNAME/hm-personalization-day-10
```

Once the private run completes, download the aggregate audit. Runtime and memory use can vary between runs.

```sh
kaggle kernels output YOUR_USERNAME/hm-personalization-day-10 -p artifacts/day10 --file-pattern 'week_audit[.]json$'
```

To check the published totals and run the synthetic tests locally, install `requirements.txt` and run `python -m unittest discover -s tests -p test_day10.py -v`.

### Reproduce Day 11 on Kaggle

Attach the private outputs of Days 2 and 4 through the builder. Day 4 must include the four training weeks starting July 29 through August 19. The [retrieval experiment](src/day11.py) uses all four to pick one pair of source limits, then scores the same eligible buyers as Day 9. The historical catalog and popularity counts include all qualifying shoppers.

```sh
python -m scripts.build_day11_notebook --owner YOUR_USERNAME
kaggle kernels push -p artifacts/kaggle/day11 --accelerator NvidiaTeslaT4 -t 2200
kaggle kernels status YOUR_USERNAME/hm-personalization-day-11
```

After completion, download only the aggregate report. DuckDB and Python build candidates. PyTorch on CUDA verifies both lists' AP, hit and recall for each validation buyer.

```sh
kaggle kernels output YOUR_USERNAME/hm-personalization-day-11 -p artifacts/day11 --file-pattern 'retrieval[.]json$'
```

Compare `artifacts/day11/hm_day11/retrieval.json` with the [published results](reports/day-11/retrieval.json). Install `requirements-eda.txt` and run `python -m src.retrieval_plot` to regenerate the figure. Run `python -m unittest discover -s tests -p test_day11.py -v` to check the selected pool, source counts and agreement with Day 9.

### Reproduce Day 12 on Kaggle

Use the same private Day 2 and Day 4 outputs as Day 11. The [builder](scripts/build_day12_notebook.py) bundles the B2 source code, [historical aggregates](sql/07_candidate_features.sql) and [feature construction](src/candidate_features.py). The two inputs must belong to the same Kaggle account. Keep the Parquet files in the private notebook.

```sh
python -m scripts.build_day12_notebook --owner YOUR_USERNAME
kaggle kernels push -p artifacts/kaggle/day12 --accelerator NvidiaTeslaT4 -t 2700
kaggle kernels status YOUR_USERNAME/hm-personalization-day-12
```

After completion, download the aggregate audit only.

```sh
kaggle kernels output YOUR_USERNAME/hm-personalization-day-12 -p artifacts/day12 --file-pattern 'candidate_audit[.]json$'
```

Compare `artifacts/day12/hm_day12/candidate_audit.json` with the [published counts](reports/day-12/candidate_audit.json). Runtime and compressed size can vary. Run `python -m unittest discover -s tests -p test_day12.py -v` for the feature and leakage checks. Install `requirements-eda.txt` and run `python -m src.candidate_plot` to redraw the [weekly match chart](reports/day-12/candidate_matches.png).

### Reproduce Day 13 on Kaggle

The [notebook builder](scripts/build_day13_notebook.py) attaches the same owner's private Day 2, 4 and 12 outputs. The [training code](src/ranker.py) reads the four training partitions and fits one fixed [configuration](config.toml). The [evaluation](src/day13.py) reloads the saved model, reranks every validation list and verifies each buyer's scores on CUDA.

```sh
python -m scripts.build_day13_notebook --owner YOUR_USERNAME
kaggle kernels push -p artifacts/kaggle/day13 --accelerator NvidiaTeslaT4 -t 2700
kaggle kernels status YOUR_USERNAME/hm-personalization-day-13
```

Keep `hm_day13/ranker.txt` private on Kaggle. After completion, download the aggregate report only.

```sh
kaggle kernels output YOUR_USERNAME/hm-personalization-day-13 -p artifacts/day13 --file-pattern 'ranker_audit[.]json$'
```

Compare `artifacts/day13/hm_day13/ranker_audit.json` with the [published audit](reports/day-13/ranker_audit.json). Check the recorded LightGBM version and device before comparing results. The notebook requests the OpenCL GPU learner and records a CPU fallback if that backend is unavailable. CUDA is required for stable sorting and independent score checks in either case. Run `python -m unittest discover -s tests -p test_day13.py -v` for the group, scoring and leakage tests.

The [Day 13 report](reports/day-13/lambdarank.md) includes the weekly scores, training population and runtime. Install `requirements-eda.txt` and run `python -m src.ranker_plot` to regenerate the [paired match chart](reports/day-13/paired_hits.png).

### Reproduce Day 14 on Kaggle

Run Days 2, 4, 12 and 13 under one account. The [Day 14 builder](scripts/build_day14_notebook.py) attaches those private outputs, including the saved Day 13 model. Keep the same LightGBM version and the original `[ranker]` settings. The [comparison](src/day14.py) replays L1 and fits L2 and L3 on the same training rows. Only `lambdarank_truncation_level` changes between trials. The [configuration](config.toml) records the two new levels and trial order.

```sh
python -m scripts.build_day14_notebook --owner YOUR_USERNAME
kaggle kernels push -p artifacts/kaggle/day14 --accelerator NvidiaTeslaT4 -t 3600
kaggle kernels status YOUR_USERNAME/hm-personalization-day-14
```

Keep `L2.txt` and `L3.txt` private. After completion, download the aggregate results only.

```sh
kaggle kernels output YOUR_USERNAME/hm-personalization-day-14 -p artifacts/day14 --file-pattern 'validation_comparison[.]json$'
```

Compare `artifacts/day14/hm_day14/validation_comparison.json` with the [published scores and timings](reports/day-14/validation_comparison.json). Compare the three weekly scores before using the mean. GPU training and elapsed time can vary across runs. Run `python -m unittest discover -s tests -p test_day14.py -v` for the selection and replay checks. Install `requirements-eda.txt` and run `python -m src.model_comparison_plot` to redraw the [weekly chart](reports/day-14/weekly_map.png).

### Reproduce Day 15 on Kaggle

The [notebook builder](scripts/build_day15_notebook.py) attaches private outputs from Days 2, 4, 12, 13 and 14 under one account. The [refit](src/day15.py) reads the selected model and fixes each recency group's policy from Day 14 before fitting the reduced model. Use the same LightGBM version and training settings as Day 14.

```sh
python -m scripts.build_day15_notebook --owner YOUR_USERNAME
kaggle kernels push -p artifacts/kaggle/day15 --accelerator NvidiaTeslaT4 -t 2700
kaggle kernels status YOUR_USERNAME/hm-personalization-day-15
```

Keep `hm_day15/reduced.txt` private. After completion, retrieve the aggregate report only.

```sh
kaggle kernels output YOUR_USERNAME/hm-personalization-day-15 -p artifacts/day15 --file-pattern 'ablation[.]json$'
```

Compare `artifacts/day15/hm_day15/ablation.json` with the [published results](reports/day-15/ablation.json). The [decomposition](src/decomposition.py) checks that each week's group contributions sum to its full change. Run `python -m unittest discover -s tests -p test_day15.py -v` for the hand calculations, feature checks and policy replay. Install `requirements-eda.txt` and run `python -m src.ablation_plot` to redraw the [chart](reports/day-15/repeat_features.png).

### Verify Day 16

After installing `requirements.txt`, verify the [frozen comparison](frozen.json) locally using only published configuration, code and aggregate results.

```sh
python -m src.day16
python -m unittest discover -s tests -p test_day16.py -v
```

The [verifier](src/day16.py) recomputes selection, routing and the coverage decision. It also checks the input hashes. The separate command `python -m src.day16 --require-test-ready` should exit with code 1 and report `catalog_coverage`. Neither command loads Test. The original `--create` operation refuses to overwrite an existing decision. [Read the sampling plan and decision criteria](reports/day-16/decision.md#what-is-frozen).

To repeat the optional model check, use the original private Day 12 and Day 14 notebook outputs under one account. The [builder](scripts/build_day16_notebook.py) attaches only those outputs. LightGBM predicts on CPU and CUDA sorts the validation scores.

```sh
python -m scripts.build_day16_notebook --owner YOUR_USERNAME
kaggle kernels push -p artifacts/kaggle/day16 --accelerator NvidiaTeslaT4 -t 1200
kaggle kernels status YOUR_USERNAME/hm-personalization-day-16
```

After completion, retrieve only the model identity report.

```sh
kaggle kernels output YOUR_USERNAME/hm-personalization-day-16 -p artifacts/day16 --file-pattern 'model_identity[.]json$'
```

Compare the SHA-256 and weekly counts with the [published record](reports/day-16/model_identity.json). If the original weights are already available privately, `python -m src.day16 --model PATH_TO_L3.txt` checks the file directly. A fresh training run may produce different bytes. Keep weights and individual recommendations private.

### Replay Day 17 on Validation

For a local check, install `requirements.txt` and run the following from the repository root.

```sh
python -m src.validation_report
python -m unittest tests.test_day17 -v
```

The [report command](src/validation_report.py) validates the [published aggregates](reports/day-17/validation.json), checks that identical scores yield two zero differences and four zero bounds, and prints the [report](reports/day-17/replay.md). Tests run the SQL and ranking pipeline on synthetic purchases. To redraw the [interval plot](reports/day-17/intervals.png), install `requirements-eda.txt` and run `python -m src.interval_plot`.

For the full H&M replay, use the original private Day 2 and Day 14 outputs under one Kaggle account. The [builder](scripts/build_day17_notebook.py) bundles the public evidence so the notebook can verify the frozen decision offline. The [runner](src/day17.py) reads only `hm_day02/development/transactions.parquet` and the original `hm_day14/L3.txt` from those outputs. It rebuilds eligibility, outcomes, candidate lists and features. It has no option to switch to Test or refit the ranker.

```sh
python -m scripts.build_day17_notebook --owner YOUR_USERNAME
kaggle kernels push -p artifacts/kaggle/day17 --accelerator NvidiaTeslaT4 -t 2400
kaggle kernels status YOUR_USERNAME/hm-personalization-day-17
```

After completion, retrieve the aggregate report and check it locally.

```sh
kaggle kernels output YOUR_USERNAME/hm-personalization-day-17 -p artifacts/day17 --file-pattern 'validation[.]json$'
python -m src.validation_report --input artifacts/day17/hm_day17/validation.json
```

The command compares all three `H_minus_B0` entries with the [published replay](reports/day-17/validation.json). Runtime can vary. Recomputing the intervals requires buyer-level scores, which stay in memory on Kaggle. No reserved-week outcomes are needed.

### Verify the Day 18 audit

Run the public checks with `requirements.txt` installed. These commands reconcile the [audit](reports/day-18/audit.json) with prior results and exercise the time boundaries, changed purchases and corrupted features on synthetic examples.

```sh
python -m src.day18
python -m unittest tests.test_day18 -v
```

The [private GPU notebook](scripts/build_day18_notebook.py) requires the original Day 2, 12 and 14 outputs. For each validation date, the [audit](src/day18.py) rebuilds the history and counts purchases directly. It compares the model inputs and complete ordered lists against a separate replay of the saved validation partitions. Use the same account as the upstream notebooks.

```sh
python -m scripts.build_day18_notebook --owner YOUR_USERNAME
kaggle kernels push -p artifacts/kaggle/day18 --accelerator NvidiaTeslaT4 -t 2400
kaggle kernels status YOUR_USERNAME/hm-personalization-day-18
```

After completion, download only the aggregate audit. The verifier checks all three weeks against the published run and allows runtime to vary.

```sh
kaggle kernels output YOUR_USERNAME/hm-personalization-day-18 -p artifacts/day18 --file-pattern 'audit[.]json$'
python -m src.day18 --input artifacts/day18/hm_day18/audit.json
```

### Review the reserved week

Run `python -m src.holdout_report` to verify the saved cohort counts, paired differences, secondary comparison and A/B decision. With `requirements-eda.txt` installed, `python -m src.holdout_plot` redraws the chart. Both commands use the [public aggregates](reports/day-19/metrics.json). The one Test evaluation has been used. The builder and runner refuse another attempt when the saved result is present.

### Verify the Day 19 decision

The [original gate](reports/day-19/original_gate.json) blocked L3 on coverage. After examining three changes on Validation, we recorded a [pre-Test amendment](frozen-r2.json) that protects up to two past purchases. R2 retained 98.37% of B1's coverage. The [Day 19 decision](reports/day-19/decision.md) explains the cost in ranking accuracy and the change in policy.

```sh
python -m src.day19
python -m unittest tests.test_day19 -v
```

The default command checks both decisions and the public validation aggregates. The tests use synthetic records to exercise the [scoring path](src/day19.py), including private per-buyer Parquet output and rejection of a repeat attempt in the same workspace. The original Day 16 gate continues to describe L3. The separate R2 amendment governs the one reserved evaluation.

Install `requirements-eda.txt` and run `python -m src.coverage_plot` to regenerate the [comparison chart](reports/day-19/coverage.png).

To reproduce the exploratory analysis, use the original private Day 2 and Day 14 outputs. The [notebook](scripts/build_day19_notebook.py) reads the development partition and the L3 weights. It does not package the Test runner.

```sh
python -m scripts.build_day19_notebook --owner YOUR_USERNAME
kaggle kernels push -p artifacts/kaggle/day19 --accelerator NvidiaTeslaT4 -t 2400
kaggle kernels status YOUR_USERNAME/hm-personalization-day-19
```

After completion, retrieve the [validation aggregates](reports/day-19/coverage.json) and compare weekly metrics and hit counts. Runtime may differ.

```sh
kaggle kernels output YOUR_USERNAME/hm-personalization-day-19 -p artifacts/day19 --file-pattern 'coverage[.]json$'
python -m src.day19 --probe artifacts/day19/hm_day19/coverage.json
```

### Verify the Day 20 error analysis

Check the [published counts](reports/day-20/errors.json) against the single reserved evaluation. Both commands use public aggregates and synthetic test cases. To regenerate the [paired comparison](reports/day-20/paired.png), install `requirements-eda.txt` and run `python -m src.error_plot`.

```sh
python -m src.error_report
python -m unittest tests.test_day20 -v
```

The [private review notebook](scripts/build_day20_notebook.py) requires the existing Day 19 Test notebook output. It reads the saved scores, review lists and aggregate metrics without accessing transactions or model weights. Keep the 30 case notes on Kaggle. The public checks above work without private access.

```sh
python -m scripts.build_day20_notebook --owner YOUR_USERNAME
kaggle kernels push -p artifacts/kaggle/day20 --accelerator NvidiaTeslaT4 -t 900
kaggle kernels status YOUR_USERNAME/hm-personalization-day-20
```

After completion, download only the aggregate file and compare it with the published results.

```sh
kaggle kernels output YOUR_USERNAME/hm-personalization-day-20 -p artifacts/day20 --file-pattern 'errors[.]json$'
python -m src.error_report --input artifacts/day20/hm_day20/errors.json
```
