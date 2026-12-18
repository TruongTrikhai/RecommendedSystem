# Can the published recommendation results be reproduced?

**Both GPU replays reproduced all three validation weeks. Only elapsed times changed.** We cloned [commit 70317ba](https://github.com/TruongTrikhai/RecommendedSystem/commit/70317ba4c5881f8fc1e9f5dcbef54ac1f3a21826) from GitHub and used the saved Test record for verification. The recommendation is still to [run a randomized homepage experiment](../decision_memo.md).

## Check a fresh clone

Run these commands from the repository root in a fresh Python 3.12 environment. The demo fits a small model on fictional purchases. The last command checks the published H&M evidence using only aggregate files.

```sh
python -m pip install -r requirements-dashboard.txt
python -m pip check
python -m src.demo
python -m unittest discover -s tests -v
python -m src.day29
```

The clean Windows clone contained no local data, model directory or existing virtual environment. We installed the same requirements as [CI](../../.github/workflows/ci.yml) into a new environment. Python 3.12.10, DuckDB 1.3.2, NumPy 2.5.5 and LightGBM 4.6.0 ran all 293 tests at the reference commit. The demo, report checks and both document checks passed. The checkout remained clean. The [rendered Validation report](../day-17/replay.md) matched the checked-in Markdown exactly after normalizing line endings.

We also compared the 15 archived Kaggle aggregate files from Days 6 and 8–20 with their published counterparts, including both Day 19 runs. All SHA-256 digests matched after normalizing line endings. The check used the revised Day 6 and Day 9 outputs for the four-week training calendar.

## Validation on the original purchases

The [Day 17 replay](../reproduction.md#replay-day-17-on-validation) checks B0, B1, B2, L3 and the original policy H, which used L3 in every recency group. The [Day 19 comparison](../reproduction.md#verify-the-day-19-decision) adds R1, R2 and R4. Both runs used the same development transactions, the original L3 weights and three weekly cutoffs. The model was never refitted. The updated SQL for [eligibility](../../sql/01_customer_week.sql) and [outcomes](../../sql/02_weekly_outcomes.sql) was the only source change in the two notebook bundles.

Both private Kaggle notebooks used a Tesla T4 for sorting and independent score checks. The Day 17 replay took 453.59 seconds (originally 441.36). The coverage comparison took 363.29 seconds (originally 367.45). Every other JSON field matched, including all weekly paired intervals. Rendering the fresh replay changed only the sentence reporting its runtime.

The table shows the identical scores from both the published and fresh runs.

| Week starting | Eligible buyers | L3 MAP@12 | R2 MAP@12 | R2 HitRate@12 |
| --- | ---: | ---: | ---: | ---: |
| 2020-08-26 | 59,580 | 0.028043 | 0.027921 | 11.22% |
| 2020-09-02 | 56,032 | 0.032684 | 0.032531 | 12.27% |
| 2020-09-09 | 53,384 | 0.036130 | 0.035974 | 13.22% |

These are 168,996 buyer–weeks. A customer can enter multiple weeks. The [independent audit](../day-18/audit.md) also counted 99,284 buyer–weeks where no purchased item reached the candidate pool. All of them contributed zero to the ranking metrics.

To check a new private run, follow the two Validation guides above. Save the two new JSON files in separate output folders. Compare them with the published [replay](../day-17/validation.json) and [coverage study](../day-19/coverage.json) by passing the new paths in this order.

```sh
python -m src.day29 --compare artifacts/day29/replay/hm_day17/validation.json artifacts/day29/coverage/hm_day19/coverage.json
```

The [checker](../../src/day29.py) compares the complete JSON objects, including recency groups, the paired bootstrap results, GPU check counts and the model hash. It ignores only the top-level runtime. Different software or GPU metadata can therefore fail this strict comparison even when the ranking metrics agree.

## Verify Test without rerunning it

1. [Commit f6f390e](https://github.com/TruongTrikhai/RecommendedSystem/commit/f6f390ed27f7271d91cab409d58a82dd9547da08) recorded the [R2 amendment](../../frozen-r2.json). All 35 embedded source and evidence files in the archived private Test notebook matched that commit. Its configuration enabled the GPU and disabled internet access.
2. The next commit, [6c639a1](https://github.com/TruongTrikhai/RecommendedSystem/commit/6c639a1bcf6502cf0cf79cbbf2573df8f3773fe7), added the [saved Test metrics](../day-19/metrics.json). That record reports one evaluation on September 16–22, 2020, with 534,006 eligible customers and 50,517 buyers. H means R2 here. The archived log confirms the buyer count, Tesla T4 and A/B recommendation.
3. The saved run took 161.82 seconds. LightGBM predicted on CPU. A Tesla T4 with PyTorch 2.11.0+cu130 checked 252,585 buyer–method results across five methods. The [error analysis](../day-20/errors.json) references the same metrics file by SHA-256. The checker prints the hashes of the L3 weights, R2 decision and Test metrics.

The public check verifies the recorded decision, counts and hashes. Recomputing Test scores or buyer-level intervals would require private records. No Test job was launched for this review.

## Publication checks

We reviewed the reference clone’s 30 commits, 192 distinct paths and 347 unique file contents. Checks covered raw data and model filenames, common credential patterns, customer-like identifiers, public JSON fields, notebook text and outputs, PDF text and image metadata. The 64-digit hexadecimal strings found in public JSON were recorded checksums. No raw transaction files, customer identifiers or access tokens were flagged. Pattern checks have limits. They cannot rule out every possible disclosure.

The [regression tests](../../tests/test_day29.py) check aggregate fields, reject changes in the supplied Validation files and verify that the local check does not open DuckDB, instantiate a LightGBM model or call the Test runner. The [Git attributes](../../.gitattributes) keep JSON line endings consistent across Windows and Linux.
