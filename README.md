# Should a fashion retailer personalize its 12 homepage picks?

For shoppers who bought something in the last 90 days, would a personalized list rank next week's purchases above a shared list of bestsellers?

This study uses the [H&M Personalized Fashion Recommendations dataset](https://www.kaggle.com/competitions/h-and-m-personalized-fashion-recommendations/data). The homepage placement is a hypothetical product scenario. Historical purchases can tell us how well a list matches what people buy. Measuring incremental sales would require a randomized experiment.

## Validation results

Adding same-day co-purchases to the purchase-history rule improved **Recall@200 from 20.37% to 21.67%**. At the same 200-item limit, B2 recovered 13,201 purchases and displaced 8,682. The 31–90 day group lost 436 matches on balance. [Review the trade-off by week and recency](reports/day-09/copurchases.md).

| Method | MAP@12 | HitRate@12 | Recall@200 |
| --- | ---: | ---: | ---: |
| B0 · Bestsellers | 0.00696 | 6.13% | 17.31% |
| B1 · Past purchases first | 0.02767 | 10.17% | 20.37% |
| B2 · Add co-purchases | **0.02836** | **10.44%** | **21.67%** |

Scores average three validation weeks equally. The next ranking experiment will use the same candidates as B2.

**Independent check.** For September 9–15, a separate Python implementation reproduced all 1,612,668 ordered lists and 160,152 buyer–method score sets. That week, **25.88% of buyers** had no purchases in the previous 90 days and fell outside the personalized comparison. [Review the audit, denominators and memory use](reports/day-10/audit.md).

### Why look at recency?

Putting past purchases first raised mean **MAP@12 from 0.00696 to 0.02767** across three validation weeks. The rule beat bestsellers on MAP@12 in each week. HitRate@12 rose from 6.13% to 10.17% overall, but fell in all three weeks for buyers whose last purchase was 31–90 days earlier.

![Change in buyers with a top-12 match per 1,000. The most recent group gained 155.8 and the 31–90 day group lost 9.5.](reports/day-08/hit_rate.png)

The comparison covers 168,996 buyer–weeks. The reserved week remains closed. [See the weekly scores, paired gains and losses](reports/day-08/baselines.md) or [inspect the aggregates](reports/day-08/validation.json).

## What purchase history can tell us

![Training weeks, August 12–25, 2020. Seven-day purchase rates declined from 18.67% to 6.88% as the time since the previous purchase increased.](reports/day-06/purchase_rate.png)

Recent shoppers often returned to buy something different. In the two training weeks, **90.32% of the items they bought** were absent from their own 90-day purchase history, counting each article once per shopper per week. This motivated the comparison with co-purchases.

[Explore the notebook](notebooks/01_customer_behavior.ipynb) · [View the weekly repeat chart and analysis](reports/day-06/customer_behavior.md)

## Study progress

**Study design.** The [decision brief](reports/day-01/brief.md), [configuration](config.toml), and [decision rules](src/protocol.py) define the comparison before model fitting.

**Data preparation.** The [Day 2 audit](reports/day-02/data_quality.md) covers Parquet conversion, reference keys, missing values, repeated purchases, and separation of the reserved week.

**Customer history.** The [weekly SQL](sql/01_customer_week.sql) calculates purchase frequency and recency at each prediction date. The [Day 3 checks](reports/day-03/customer_week.md) cover eligibility, the 90-day boundary and independent GPU verification.

**Seven-day purchases.** The [Day 4 analysis](reports/day-04/weekly_outcomes.md) finds that 3.59% of purchased customer–item pairs across five development weeks repeat an exact article from the previous 90 days. The [label query](sql/02_weekly_outcomes.sql) preserves customers who made no purchase.

**Customer segments.** Shoppers who last bought 1–7 days earlier accounted for 13.85% of eligible customer–weeks and 65.25% of repeat item labels. The [Day 5 report](reports/day-05/segments.md) compares all three groups by week and explains why a growing group can have more buyers even as its purchase rate falls.

**Ranking metrics.** The [weekly evaluator](src/metrics.py) scores any ordered list against the same eligible cohort and catalog. The [Day 7 hand calculation](reports/day-07/metrics.md) shows how reordering a fixed set of candidates can improve MAP@12 while HitRate@12 and Recall@200 stay unchanged. All ranking examples use synthetic purchases.

## Run the example

From the repository root, use Python 3.12 in a virtual environment. The Day 1 example uses the standard library. The data preparation tests create synthetic inputs in temporary directories and run DuckDB locally. They require no GPU or Kaggle account.

```sh
python -m pip install -r requirements.txt
python -m src.day01
python -m src.day07
python -m unittest discover -s tests -v
```

The Day 1 example prints the prediction windows and scores two lists for five synthetic shoppers. Both lists match a purchase for two of the three buyers. One ranks the correct items earlier. The [worked example](reports/day-01/brief.md#worked-example) shows why MAP@12 changes while HitRate@12 stays the same.

The Day 7 example moves one purchased item from rank 13 to rank 2 for a single shopper. It prints the before-and-after ranking metrics, catalog coverage and share of recommendations that repeat a past purchase. Both examples run with the Python standard library.

## Methods and evaluation calendar

| Method | What it tests |
| --- | --- |
| B0 · Popularity | How far can the same 12 bestsellers take us? Rank items by distinct buyers over the previous seven days. |
| B1 · Repeat purchases | Prioritize recently purchased items and fill remaining slots with bestsellers. |
| B2 · Co-purchases | Add items that other shoppers bought together on the same day. Keep up to 200 unique candidates. |
| L · Learned ranking | Use LightGBM LambdaRank to reorder the exact B2 candidates. This isolates the effect of ranking. |

Select one challenger on three validation weeks. Compare it against B0 on one reserved week. Report ranking quality alongside the number of buyers reached and the range of products shown.

| Stage | Week starts in 2020 | Purpose |
| --- | --- | --- |
| Training | Aug 12, Aug 19 | Construct historical features and labels for the ranker. |
| Validation | Aug 26, Sep 2, Sep 9 | Compare configurations using equally weighted weeks. |
| Holdout | Sep 16 | Evaluate the frozen comparison once, through Sep 22. |

## Data and compute

Local development and CI use synthetic fixtures. Full transaction processing and any GPU work belong on Kaggle. Access to the competition data requires accepting its rules. Keep customer records, credentials, and model artifacts out of Git.

### Reproduce Day 2 on Kaggle

Use a Kaggle account with access to the [competition](https://www.kaggle.com/competitions/h-and-m-personalized-fashion-recommendations/rules) and an authenticated Kaggle CLI. Replace `YOUR_USERNAME` below. Pushing again creates a new version of the same private notebook.

```sh
python -m pip install -r requirements-kaggle.txt
python scripts/build_day02_notebook.py --owner YOUR_USERNAME
kaggle kernels push -p artifacts/kaggle/day02 -t 1800
kaggle kernels status YOUR_USERNAME/hm-personalization-day-02
```

The builder packages only the configuration and Python modules used for ingestion. The notebook attaches the three required competition CSVs, runs on CPU with internet disabled, and writes to `/kaggle/working/hm_day02/`. Keep the outputs private. Download just the audit with the following command.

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
kaggle kernels output YOUR_USERNAME/hm-personalization-day-03 -p artifacts/day03 --file-pattern 'weekly_audit[.]json$'
```

Wait for the run to complete before downloading the audit. The notebook uses DuckDB for SQL and requires CUDA for the [independent check](src/gpu_check.py). A missing GPU or any mismatch stops the run. The private output is `hm_day03/customer_week.parquet`. The September 16 snapshot contains only pre-cutoff features. Use the two training dates for initial behavioral analysis.

### Reproduce Day 4 on Kaggle

The private notebook attaches both earlier outputs. It reads only the development transactions and the customer history table. Keep those inputs and the two labeled Parquet tables private.

```sh
python -m scripts.build_day04_notebook --owner YOUR_USERNAME
kaggle kernels push -p artifacts/kaggle/day04 --accelerator NvidiaTeslaT4 -t 1200
kaggle kernels status YOUR_USERNAME/hm-personalization-day-04
```

After completion, download the aggregate audit.

```sh
kaggle kernels output YOUR_USERNAME/hm-personalization-day-04 -p artifacts/day04 --file-pattern 'outcomes_audit[.]json$'
```

Use `hm_day04/weekly_outcomes.parquet` to count eligible shoppers and buyers. Use `hm_day04/weekly_items.parquet` for the purchased article IDs, including items that a future candidate generator might miss. Keep the seven-day outcomes out of model inputs.

### Reproduce Day 5 on Kaggle

Run after the private Day 4 notebook finishes. The [segment query](sql/03_segments.sql) reads the weekly outcomes. The [audit](src/day05.py) checks the weekly totals against the Day 4 JSON and requires an independent CUDA check on Kaggle.

```sh
python -m scripts.build_day05_notebook --owner YOUR_USERNAME
kaggle kernels push -p artifacts/kaggle/day05 --accelerator NvidiaTeslaT4 -t 1200
kaggle kernels status YOUR_USERNAME/hm-personalization-day-05
```

After completion, download the aggregate audit to review the 15 rows.

```sh
kaggle kernels output YOUR_USERNAME/hm-personalization-day-05 -p artifacts/day05 --file-pattern 'segments_audit[.]json$'
```

The output `hm_day05/segments.parquet` contains one row per prediction date and recency group. Rates are fractions. Changes ending in `_pp` are percentage points. The first week has no previous-week comparison.

### Reproduce Day 6

Run from the repository root to rebuild both figures from the included aggregate counts and intervals. You can also run [01_customer_behavior.ipynb](notebooks/01_customer_behavior.ipynb) in the same Python environment. No Kaggle access is needed for either step.

```sh
python -m pip install -r requirements-eda.txt
python -m src.behavior_plots
```

To recompute the customer bootstrap, use the private Day 4 and Day 5 outputs on Kaggle. The GPU resamples customers across the two training weeks. Matplotlib renders the figures locally.

```sh
python -m scripts.build_day06_notebook --owner YOUR_USERNAME
kaggle kernels push -p artifacts/kaggle/day06 --accelerator NvidiaTeslaT4 -t 1200
kaggle kernels status YOUR_USERNAME/hm-personalization-day-06
```

After completion, download the aggregate results and compare them with the [public summary](reports/day-06/behavior_summary.json).

```sh
kaggle kernels output YOUR_USERNAME/hm-personalization-day-06 -p artifacts/day06 --file-pattern 'behavior_summary[.]json$'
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

After completion, download the aggregate results. Compare `artifacts/day09/hm_day09/copurchases.json` with the [published totals](reports/day-09/copurchases.json). The `only_B2` count tracks purchases recovered and `only_B1` tracks purchases displaced. Each customer–article pair counts once per week.

```sh
kaggle kernels output YOUR_USERNAME/hm-personalization-day-09 -p artifacts/day09 --file-pattern 'copurchases[.]json$'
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
