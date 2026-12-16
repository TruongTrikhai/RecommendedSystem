# Should a fashion retailer personalize its 12 homepage picks?

For shoppers who bought something in the last 90 days, would a personalized list rank next week's purchases above a shared list of bestsellers?

This study uses the [H&M Personalized Fashion Recommendations dataset](https://www.kaggle.com/competitions/h-and-m-personalized-fashion-recommendations/data). The homepage placement is a hypothetical product scenario. Historical purchases can tell us how well a list matches what people buy. Measuring incremental sales would require a randomized experiment.

**Day 1 · Study design.** The [decision brief](reports/day-01/brief.md), [configuration](config.toml), and [decision rules](src/protocol.py) are ready. All examples use synthetic shoppers. No H&M data has been processed or scored.

## Run the example

From the repository root, use Python 3.11 or newer. The example and tests use the standard library.

```sh
python -m src.day01
python -m unittest discover -s tests -v
```

The first command prints the prediction windows and scores two lists for five synthetic shoppers. Both lists match a purchase for two of the three buyers. One ranks the correct items earlier. The [worked example](reports/day-01/brief.md#worked-example) shows why MAP@12 changes while HitRate@12 stays the same.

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

The next step is to prepare the transaction history on Kaggle, preserve article IDs as strings, and isolate the holdout before exploratory analysis.
