# Should a fashion retailer personalize its 12 homepage picks?

For shoppers who bought something in the last 90 days, would a personalized list rank next week's purchases above a shared list of bestsellers?

This study uses the [H&M Personalized Fashion Recommendations dataset](https://www.kaggle.com/competitions/h-and-m-personalized-fashion-recommendations/data). The homepage placement is a hypothetical product scenario. Historical purchases can tell us how well a list matches what people buy. Measuring incremental sales would require a randomized experiment.

**Study design.** The [decision brief](reports/day-01/brief.md), [configuration](config.toml), and [decision rules](src/protocol.py) define the comparison before model fitting.

**Data preparation.** The [Day 2 audit](reports/day-02/data_quality.md) covers Parquet conversion, reference keys, missing values, repeated purchases, and separation of the reserved week. No ranking results are available yet.

## Run the example

From the repository root, use Python 3.12 in a virtual environment. The Day 1 example uses the standard library. The Day 2 tests use DuckDB and create small synthetic CSVs in temporary directories.

```sh
python -m pip install -r requirements.txt
python -m src.day01
python -m unittest discover -s tests -v
```

The Day 1 example prints the prediction windows and scores two lists for five synthetic shoppers. Both lists match a purchase for two of the three buyers. One ranks the correct items earlier. The [worked example](reports/day-01/brief.md#worked-example) shows why MAP@12 changes while HitRate@12 stays the same.

## Planned comparison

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
