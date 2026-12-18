# Would personalized homepage picks increase the seven-day purchase rate?

**Proposed A/B experiment · No live traffic or conversion results.** Compare the frozen R2 policy with shared bestsellers. The decision is whether to expand R2 to returning customers who open the homepage.

The [offline analysis](offline.md) found 70.4 more matches per 1,000 **buyers**. A match may simply predict a purchase someone would make anyway. The experiment asks how many more **assigned customers** buy within seven days when the homepage offers R2.

## Who enters and what changes?

At the first signed-in homepage open during recruitment, look back exactly 90 days for a paid order linked to the account. Record this decision once. Customers without qualifying history stay on the current experience outside the experiment.

Before requesting the list, the assignment service draws A or B with equal probability per eligible customer. Persist the draw atomically under the experiment and account keys. Reuse it across devices and visits, including the last enrollee's entire follow-up. Close recruitment at the predeclared target without looking at purchase rates.

| Arm | Policy | What the customer receives |
| --- | --- | --- |
| A | B0 | The 12 bestsellers ranked by distinct buyers over the previous seven days |
| B | [R2](../frozen-r2.json) | B2 retrieves 200 candidates. L3 orders them and R2 protects up to two less popular past purchases in the top 12. |

Keep placement, layout, 12 slots, inventory rules and refresh schedule identical. Pin both policy versions. An error or timeout stays attributed to the original arm. Record the failure even if the page subsequently recovers.

## Count each customer once

| Population | Membership | Use |
| --- | --- | --- |
| Eligible | First signed-in open with a paid order in the preceding 90 days | Reconcile admissions against the assignment log |
| Assigned | A persisted A or B decision before the first list request | **Primary denominator** in each arm |
| Exposed | At least one recorded list impression during follow-up | Check delivery and visibility |
| Buyer | At least one paid order during follow-up, regardless of exposure, click or product | **Primary numerator** in each arm |

A buyer can miss the list entirely. Use impressions and clicks for diagnostics. Restricting the primary analysis to viewers or clickers can bias the comparison because assignment can affect both behaviors.

**Primary outcome** — For each arm, divide unique buyers by all assigned customers. Count any linked paid order from assignment inclusive to 168 hours later exclusive. Multiple orders count once. Keep non-clickers, failed loads and customers with no purchase. This estimates the intention-to-treat effect of assigning R2.

## Sample size and duration

**Plan for 31,234 customers per arm and about 39 days** if the team wants 80% power to detect a rise in the seven-day purchase rate from 5.00% to 5.50%. That is a gain of 0.50 percentage points (pp), or 10% relative to the assumed baseline.

These are planning assumptions. The three rows are alternative designs for one fixed-horizon test. Each assumes independent accounts, a 50/50 split, a two-sided significance level of 5%, 80% power and **2,000 newly assigned customers per day across both arms**. Returning visits do not add to enrollment.

| MDE | B rate | Per arm | Total assigned | Enrollment days | Follow-up days | Total days |
| ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| +0.25 pp | 5.25% | 122,124 | 244,248 | 123 | 7 | 130 |
| +0.50 pp | 5.50% | 31,234 | 62,468 | 32 | 7 | 39 |
| +1.00 pp | 6.00% | 8,158 | 16,316 | 9 | 7 | 16 |

The minimum detectable effect (MDE) is the true increase used to size the test for the target power. The middle design matches the proposed minimum useful gain. The [power curves](day-22/power.png) show that the 16-day design would detect a true 0.50 pp increase only about 30% of the time. Detecting half that increase with 80% power would take about 130 days.

Power describes the probability of rejecting equal rates. Rollout also requires a large enough **observed** gain and acceptable service performance. The chance of meeting all rollout rules can therefore be lower than 80%.

### How the estimates were calculated

For control rate $p_A$, assumed treatment rate $p_B$, absolute difference $d=p_B-p_A$ and mean $m=(p_A+p_B)/2$, use the equal-allocation normal approximation without a continuity correction. The $z$ values are standard normal quantiles.

$$
n_{\text{per arm}} = \left\lceil
\frac{\left(z_{0.975}\sqrt{2m(1-m)} + z_{0.80}\sqrt{p_A(1-p_A)+p_B(1-p_B)}\right)^2}{d^2}
\right\rceil
$$

For the middle design, round 31,233.44 up to 31,234 per arm. Dividing 62,468 assignments by 2,000 gives 31.234 days, so allow 32 enrollment days. Earlier customers complete follow-up while enrollment continues. Allow seven more days after the last assignment.

At 1,000 new assignments per day the same design takes about 70 days. At 4,000 it takes about 23. Actual traffic, random allocation imbalance and late data can delay the final analysis. Stop enrolling once both arms reach the agreed target and keep every assignment, including any excess in the larger arm.

Reproduce the table with `python -m src.day22`. The [calculator](../src/day22.py) also evaluates both tails of the normal approximation for the [power curves](../src/power_plot.py). The [checks](../tests/test_day22.py) verify rounding, the time budget and the published numbers.

## When to read the result

1. **Before enrollment**, measure the current purchase rate and daily eligible traffic on this same homepage population. Lock sample size, eligibility, policies, analysis and decision limits. The [historical buyer comparison](day-19/test.md) cannot supply the homepage conversion baseline.
2. **During enrollment**, monitor logging, assignment balance and service health. Check the 50/50 split on unique assignments using a Pearson sample ratio check. Investigate a p-value below 0.001, missing assignments, duplicate keys, arm switches or missing events before interpreting outcomes. Never drop affected customers to fix the split.
3. **After enrollment**, wait for the last person's full 168 hours and confirm that all event feeds are complete. Read the primary comparison once. Report both counts and rates, the absolute difference B minus A in percentage points and the difference per 1,000 assigned customers.

Test equal purchase rates against a two-sided alternative with a pooled two-proportion z-test at 5% significance. Use the two separate arm variances for a 95% confidence interval on the absolute difference. A positive estimate with an interval spanning zero remains inconclusive.

## What would justify rollout?

These are **illustrative planning limits**. Before enrollment, Product should confirm what five extra buyers per 1,000 assigned customers would be worth after accounting for serving costs. Engineering should verify the service limits against current performance. Analytics should check that assignments, first requests and payments reconcile with the source logs.

| Measure | Proposed rule |
| --- | --- |
| Seven-day purchase rate | Require a positive result at the 5% level, a 95% interval above zero and an estimated gain of at least 0.50 percentage points (5 buyers per 1,000 assigned). |
| First list request failure rate | The share of assigned customers whose first request errors or times out may rise by at most 0.10 percentage points. |
| First list request latency | The 95th percentile across all first requests, including failures and timeouts, may increase by at most 100 ms. |

Consider expansion only if the data checks and all three rules pass. Otherwise keep B0 and investigate. A minimum useful point estimate is a business assumption. The minimum detectable effect used for power planning answers a separate question.

Report the three pre-assignment recency groups as exploratory checks. In the [31–90 day group](day-20/analysis.md), offline R2 gained 627 matches and lost 616. Inspect this group for harm without choosing a new winner from subgroup results.

## Simulation results

**Synthetic experiments only.** At 31,234 assigned customers per arm, the test detected a simulated increase from 5.00% to 5.50% in **80.10%** of runs. With equal purchase rates, the false positive rate was **4.90%**. Both design targets fall inside their respective Monte Carlo intervals.

| Simulation | Assumed A / B | Rejections | Rate | Target | MCSE | 95% Monte Carlo interval |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| A/A | 5.00% / 5.00% | 98/2,000 | 4.90% | 5% | 0.48 pp | 4.04% to 5.94% |
| A/B | 5.00% / 5.50% | 1,602/2,000 | 80.10% | 80% | 0.89 pp | 78.29% to 81.79% |

In A/A, 52 tests favored B and 46 favored A by chance. Both directions count as false positives in a two-sided test. In A/B, all 1,602 significant differences favored B. The remaining 398 tests missed a real increase built into the simulation.

### Would every detection justify expansion?

Only **979 of 2,000 A/B runs (48.95%)** met the purchase rule. The 95% Monte Carlo interval for this share is 46.76% to 51.14%. Another 623 detected an increase but estimated it below the 0.50 pp business threshold. With 31,234 customers per arm, B needs at least 157 more buyers than A to clear that threshold. The assumed true gain sits exactly at the threshold, so sampling variation puts roughly half the estimates below it.

![Of 2,000 simulated A/B tests, 398 had no significant difference, 623 detected a gain below the business threshold and 979 passed the purchase rule.](day-23/simulation.png)

The 39-day design is a reasonable starting point for detecting a 0.50 pp gain at the assumed traffic level. A team that needs a high probability of clearing the business threshold should also evaluate plausible true gains above it. The simulation omits service failures, latency and logging problems. It cannot tell us how much R2 would change live purchases.

### How to reproduce the simulation

For each experiment, draw independent buyer counts from two binomial distributions with 31,234 trials each. The published run used NumPy 2.5.5 with PCG64, seed 42 and separate child streams for A/A and A/B. Each stream draws 2,000 counts for A and then 2,000 for B. Run the planned two-sided pooled test once per experiment. Use the unpooled 95% interval and the observed difference to check the purchase rule.

For a simulated rejection rate $r$ over $R$ repetitions, the Monte Carlo standard error (MCSE) is $\sqrt{r(1-r)/R}$. The table gives 95% Wilson intervals for the rejection frequencies. These intervals describe uncertainty from simulating a finite number of experiments. Each individual test has its own confidence interval for the purchase-rate difference.

Run `python -m src.day23` to reproduce and check the [saved counts and uncertainty estimates](day-23/simulation.json). See the [simulation code](../src/day23.py), [figure code](../src/simulation_plot.py) and [checks](../tests/test_day23.py).

## Why the denominator matters

**Synthetic example only.** Ten fictional accounts open the homepage. Eight qualify and receive assignments. One B buyer encounters a load error. The other B buyer never scrolls far enough to see the loaded list.

| Arm | Assigned | Exposed | Clicked | Buyers | Purchase rate among assigned | Purchase rate among exposed |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| A | 4 | 4 | 2 | 2 | 2/4 = 50% | 2/4 = 50% |
| B | 4 | 2 | 1 | 2 | 2/4 = 50% | 0/2 = 0% |

Both arms have the same purchase rate. Restricting the analysis to viewers creates an apparent 50 percentage point disadvantage for B. These eight assignments illustrate the calculation only.

See the [event specification](day-21/events.md), [DuckDB query](../sql/09_experiment_cohort.sql) and [synthetic tests](../tests/test_day21.py). Run `python -m src.day21` from the repository root to reproduce the counts.
