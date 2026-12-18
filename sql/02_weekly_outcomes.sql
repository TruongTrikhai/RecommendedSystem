-- Inputs: cohort from query 01, development transactions and study_weeks.
-- study_weeks contains only training and validation dates. The prediction
-- day starts the label window and is excluded from every history lookup.

-- One label per (week_start, customer_id, article_id). Count purchase rows
-- before joining history so multiple past purchases cannot inflate the counts.
CREATE TEMP TABLE weekly_items AS
WITH purchases AS (
    SELECT
        w.week_start,
        w.history_start,
        t.customer_id,
        t.article_id,
        count(*)::INTEGER AS purchase_rows
    FROM study_weeks AS w
    JOIN transactions AS t
      ON t.t_dat >= w.week_start
     AND t.t_dat < w.label_end
    JOIN cohort AS c
      ON c.week_start = w.week_start
     AND c.customer_id = t.customer_id
    GROUP BY w.week_start, w.history_start, t.customer_id, t.article_id
)
SELECT
    p.week_start,
    p.customer_id,
    p.article_id,
    p.purchase_rows,
    count(h.t_dat) > 0 AS is_repeat
FROM purchases AS p
LEFT JOIN transactions AS h
  ON h.customer_id = p.customer_id
 AND h.article_id = p.article_id
 AND h.t_dat >= p.history_start
 AND h.t_dat < p.week_start
GROUP BY p.week_start, p.customer_id, p.article_id, p.purchase_rows;

-- One outcome per (week_start, customer_id), including eligible nonbuyers.
CREATE TEMP TABLE weekly_outcomes AS
WITH totals AS (
    SELECT
        week_start,
        customer_id,
        count(*)::INTEGER AS items_7d,
        count(*) FILTER (WHERE is_repeat)::INTEGER AS repeat_items_7d,
        count(*) FILTER (WHERE NOT is_repeat)::INTEGER AS new_items_7d
    FROM weekly_items
    GROUP BY week_start, customer_id
)
SELECT
    c.week_start,
    c.split,
    c.customer_id,
    c.purchase_days,
    c.last_purchase_date,
    c.recency_days,
    t.items_7d IS NOT NULL AS bought_7d,
    coalesce(t.items_7d, 0) AS items_7d,
    coalesce(t.repeat_items_7d, 0) AS repeat_items_7d,
    coalesce(t.new_items_7d, 0) AS new_items_7d
FROM cohort AS c
LEFT JOIN totals AS t
  ON t.week_start = c.week_start
 AND t.customer_id = c.customer_id;
