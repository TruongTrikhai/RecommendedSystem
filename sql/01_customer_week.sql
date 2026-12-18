-- Inputs: transactions(customer_id, t_dat), aligned week_starts and splits.
-- Output key: (week_start, customer_id). History includes day -90 and excludes day 0.
WITH calendar AS (
    SELECT
        unnest($week_starts::DATE[]) AS week_start,
        unnest($splits::VARCHAR[]) AS split
),
purchase_days AS (
    -- Multiple items bought on one day count as one day of activity.
    SELECT DISTINCT customer_id, t_dat
    FROM transactions
),
weekly AS (
    SELECT
        c.week_start,
        c.split,
        p.customer_id,
        count(*)::INTEGER AS purchase_days,
        max(p.t_dat) AS last_purchase_date
    FROM calendar AS c
    JOIN purchase_days AS p
      ON p.t_dat >= c.week_start - $history_days::INTEGER
     AND p.t_dat < c.week_start
    GROUP BY c.week_start, c.split, p.customer_id
)
SELECT
    week_start,
    split,
    customer_id,
    purchase_days,
    last_purchase_date,
    week_start - last_purchase_date AS recency_days
FROM weekly;
