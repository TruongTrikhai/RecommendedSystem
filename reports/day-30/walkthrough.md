# Would the shopper have bought it anyway?

*A three-minute walkthrough of the H&M recommendation study.*

## 00:00–00:25 · The homepage decision

Suppose I recommend a jacket and the shopper buys it. Did my recommendation help, or was that jacket already on their shopping list?

I used H&M purchase histories to ask whether a retailer should personalize its 12 homepage picks. My recommendation was to test personalization while keeping bestsellers as the default.

## 00:25–01:00 · What could I know at prediction time?

I used DuckDB SQL to turn 31.5 million purchase records into weekly customer snapshots. A shopper qualified if they’d bought something in the previous 90 days. I built features from that history and used purchases in the next seven days as labels.

To check for leakage, I rebuilt each validation week with the history cut off at prediction time and compared the features and rankings. They matched exactly.

## 01:00–01:43 · Why did I change the ranking?

I combined past purchases, bestsellers and items often bought together to get 200 candidates per shopper. I trained LightGBM on four weeks of examples to rank them.

On validation, my best ranker covered only 63% as much of the catalog as a simple rule that put past purchases first.

I tried three adjustments on those same weeks. Protecting up to two less popular past purchases restored coverage to 98% of that benchmark, at a cost of about four hits per thousand buyers. I locked this version, R2, before opening the final week.

## 01:43–02:25 · Which buyers count?

In the held-out week, just over 50,000 eligible shoppers bought again. I counted every one of them, including buyers whose purchases never made it into the candidate pool.

Bestsellers matched at least one purchase for 6.59% of buyers. With R2 that rose to 13.63%. That’s about 70 more buyers with a match per thousand.

I resampled buyers, keeping each person’s two scores together. The 95% interval for the gain ran from about 67 to 74 per thousand within that week.

## 02:25–03:00 · How would I measure the business impact?

Nearly all the gain came from customers who’d bought in the last month. I’d track the less recent group separately.

To answer the jacket question, I’d split eligible accounts randomly, 50/50, between bestsellers and R2. I’d compare seven-day purchase rates across everyone assigned, even if the list failed to load.

I simulated the experiment. A live test would tell us whether showing the picks leads to more purchases.

## Check the numbers

| Question | Evidence |
| --- | --- |
| What went into the model? | [Purchase records](../day-02/data_quality.md) · [Weekly cohorts](../../sql/01_customer_week.sql) · [Time boundaries](../day-18/audit.md) |
| Why protect two slots? | [Ranking comparison](../day-14/comparison.md) · [Coverage trade-off](../day-19/decision.md) · [Pre-Test amendment](../../frozen-r2.json) |
| What did the model predict? | [Held-out week and paired intervals](../day-19/test.md) · [Gains and losses by recency](../day-20/analysis.md) |
| How would the retailer decide? | [Decision memo](../decision_memo.md) · [A/B design and simulation](../experiment_design.md) · [Reproducibility checks](../day-29/reproducibility.md) |
