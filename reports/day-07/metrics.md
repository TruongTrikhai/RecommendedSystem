# What changes when a purchase moves from rank 13 to rank 2?

**Synthetic example.** Moving one purchased article onto the homepage raises MAP@12 from **0.2778 to 0.3889**. The same two buyers still see at least one match, and the candidate lists contain the same items. This isolates what the ranking metric measures. Results on H&M validation weeks are still pending.

Run `python -m src.day07` from the repository root. The [example](../../src/day07.py) calls the [weekly evaluator](../../src/metrics.py) with the cutoffs from [config.toml](../../config.toml). It requires only Python 3.12.

## Check the arithmetic

Four shoppers qualify. A, B and C buy during the following week, giving a purchase rate of **3/4**. The catalog contains articles 01 through 14. Everyone starts with the same 13 candidates, ordered 01 through 13. For A alone, move article 13 into second place and shift articles 02 through 12 down one position.

| Buyer | Purchases | Original AP@12 | Reordered AP@12 | Recall@200 in both lists |
| --- | --- | ---: | ---: | ---: |
| A | 01, 01, 13, 99 | 1/3 | (1 + 2/2) / 3 = 2/3 | 2/3 |
| B | 02 | 1/2 | 1/2 | 1 |
| C | 14 | 0 | 0 | 0 |
| **Mean across buyers** | | **5/18** | **7/18** | **5/9** |

A's duplicate purchase of 01 counts once. Article 99 lies outside the historical catalog and still contributes to A's three distinct labels. C's article 14 exists in the catalog but never enters the candidate list. Both kinds of misses reduce recall.

| Weekly measure | Original | Reordered | Interpretation |
| --- | ---: | ---: | --- |
| MAP@12 | 27.78% | 38.89% | A gains a second match in the first 12 positions. |
| HitRate@12 | 2/3 | 2/3 | A and B already had a match. |
| Recall@200 | 5/9 | 5/9 | Each buyer keeps the same 13 candidates. |
| Catalog coverage | 12/14 | 13/14 | A sees article 13. B and C still see article 12. |
| Share of displayed slots with a previous purchase | 3/36 | 3/36 | Each scored buyer sees one item from their own history. |

The repeat share here describes **recommendations**. The [behavior analysis](../day-06/customer_behavior.md) counted repeats among **purchases**.

## How to score a week

1. Freeze the 90-day history before the prediction date. Its shoppers define eligibility, and the union of their articles defines the catalog. Use identical histories and seven-day labels for every method.
2. Pass one ordered list per shopper. The first 12 entries are the display and the first 200 are the retrieval pool. Short lists are valid. The evaluator rejects duplicate or out-of-catalog candidates within the scored pool.
3. Count a buyer with an empty or missing list as a miss. Keep nonbuyers in the purchase rate and exclude them from ranking, coverage and repeat share. A week without buyers has undefined ranking metrics, reported as `None`.
4. For each buyer, sum precision at matching display positions and divide by the smaller of 12 and the number of distinct purchases. Divide candidate matches by **all** distinct purchases for recall. Take the mean of each score across buyers, giving each buyer equal weight.

`evaluate_week` returns the weekly summary and scores keyed by buyer. Keep individual scores private for paired comparisons. For model selection, average the three weekly MAP@12 values with equal weight.

## Checks before comparing models

The [hand calculations](../../tests/test_day07.py) check ranks 12, 13, 200 and 201, more than 12 purchases, duplicate purchases, missed buyers, nonbuyers and an empty week. CI also compares the evaluator against exact fractions for 8,060 cases. These cover all 65 ordered lists from a four-item catalog, 31 possible nonempty purchase sets including one extra item outside the catalog, and four pairs of cutoffs.

The [DuckDB integration test](../../tests/test_day04.py) runs the weekly label query for 100 fictional shoppers. Two of 20 buyers match its fixed list, so HitRate@12 is 10% and the purchase rate is 20%.

When comparing a candidate generator with a ranker that only reorders its candidates, check that each buyer's Recall@200 stays fixed. A change would mean the comparison also changed retrieval or the evaluation inputs.

For the eventual H versus B0 comparison, [paired_intervals](../../src/metrics.py) aligns the two score sets by buyer, then uses each draw for both AP and hit differences. It rejects a missing buyer and gives exactly zero for both intervals on identical lists. These checks use synthetic scores. The reserved week remains closed.
