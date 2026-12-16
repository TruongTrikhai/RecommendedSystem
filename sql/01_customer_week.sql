-- One row per eligible customer at each configured prediction date.
-- A day with several purchases contributes one day of activity.
WITH calendar AS (
    SELECT
        unnest($week_starts::DATE[]) AS week_start,
        unnest($splits::VARCHAR[]) AS split
),
purchase_days AS (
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
