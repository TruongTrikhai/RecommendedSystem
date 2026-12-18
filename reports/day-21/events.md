# Homepage experiment event specification

This is a proposed collection contract for the [A/B design](../experiment_design.md). The H&M purchase history has no assignment or homepage impression log. All examples here are synthetic.

## Identity and timing

Use a stable pseudonymous account key across sessions, devices and the order ledger. Scope homepage keys to one `experiment_id`. The first signed-in homepage open inside the recruitment window determines eligibility for that experiment. Capture the last paid order known strictly before the open. Store UTC instants with timezone information. Use event time for attribution and ingestion time to monitor delays.

The [DuckDB schema](../../sql/08_experiment_events.sql) represents five cleaned inputs. The collector should also retain a unique source event ID, schema version and ingestion timestamp for replay and reconciliation. A repeated delivery of the same event is a retry. Collapse exact retries before loading these tables. Investigate conflicting payloads or two different assignments for one account.

| Input and owner | One row per | Fields and collection rule |
| --- | --- | --- |
| `homepage_entries` · homepage service | Experiment and customer | `experiment_id`, `customer_key`, `opened_at`, nullable `last_paid_at`. Include first opens with no prior purchase. A missing history lookup is an instrumentation error. Reserve null for a confirmed empty history. |
| `assignments` · assignment service | Experiment and assigned customer | `experiment_id`, `customer_key`, `assigned_at`, `arm`, `policy_version`, `first_request_id`. Commit before issuing the first request. On retry, return the stored assignment. |
| `deliveries` · request service and client | Experiment and list request | `experiment_id`, `request_id`, `customer_key`, `policy_version`, `requested_at`, `status`, `latency_ms`, nullable `visible_at`. Join terminal delivery and first impression by request ID. Give each subsequent attempt a new request ID. |
| `list_clicks` · client | Experiment and click | `experiment_id`, `click_id`, `request_id`, `clicked_at`, `slot` from 1 to 12. Resolve the customer through the request. A click requires a visible list. |
| `paid_orders` · order service | Paid order | `order_key`, `customer_key`, `paid_at` at first successful payment. Include linked purchases in any channel. Exclude failed payments and unpaid carts. Later refunds are outside the primary paid-order definition. |

Keep customer-level events and the assignment key mapping private. Publish aggregate counts only. The aliases `B0-v1` and `R2-v1` identify the proposed control and [locked treatment](../../frozen-r2.json) in this example. A deployment must map them to immutable serving versions.

## What counts as an impression?

A request ends when the client loads the 12-item list, reports an error or reaches the common timeout. Record the outcome as `loaded`, `error` or `timeout`. Measure elapsed milliseconds from request to that outcome on the same client clock. A retry cannot replace the first outcome in the service metrics.

Emit an impression when the loaded module first intersects the visible viewport with the page in the foreground. A server response alone cannot establish visibility. If the list remains below the fold, leave `visible_at` null. An impression records an opportunity to see the list. It cannot establish attention.

## Counting and checks

1. Check for a payment in the 2,160 hours immediately before `opened_at`. Include the lower bound and exclude the open itself. Freeze recency at this open. The three bands use elapsed times up to 168, 720 and 2,160 hours respectively. A returning account keeps the same assignment.
2. Anchor the observation window to each customer's `assigned_at`. Include the start and exclude the instant 168 hours later. Aggregate impressions and clicks to yes/no indicators. Independently identify customers with a payment in the same window. Join both summaries back to the first visit. The [query](../../sql/09_experiment_cohort.sql) retains unassigned and unexposed visitors for audit.
3. Reconcile first opens with signed-in traffic, assignments with eligible entries, request outcomes with request logs, and paid orders with the payment ledger. Check completeness by day and arm. A missing terminal event needs investigation. An explicit failure is valid data and remains in the denominator.
4. Use the earliest confirmed completion time across all feeds as the watermark. Late events can arrive out of order. Wait until every assigned customer's window is complete. A missing order counts as no purchase only after the independent ledger has caught up.
5. Report unique assigned, exposed, clicked and purchasing customers by original arm. For service health, count first errors and timeouts over all assigned customers and compute the discrete 95th percentile of first-request latency. For visibility, divide customers with an impression by all assigned customers. Purchases do not require an impression.

## Reproduce the checks

```sh
python -m src.day21
python -m unittest tests.test_day21 -v
```

The [example](../../src/day21.py) uses in-memory tables. It checks assignment coverage, policy consistency, click ordering, follow-up and the 50/50 allocation. The allocation check skips the large-sample approximation for fewer than ten customers. The [tests](../../tests/test_day21.py) include the exact 90-day eligibility and seven-day outcome boundaries, a returning shopper, a late enrollee and a deliberately imbalanced split.

The example assumes that upstream systems supply the first visits and a trustworthy watermark. Real monitoring must independently check the source logs. Missing events that never reach any input cannot be detected from these tables alone.
