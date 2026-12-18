-- Input: weekly_outcomes from query 02. Output key: (week_start, segment).
-- Assign customers by the last purchase before the prediction week.
-- The grid preserves empty bands so a missing rate never becomes a zero.
WITH bands(segment, first_day, last_day) AS (
    VALUES ('1-7', 1, 7), ('8-30', 8, 30), ('31-90', 31, 90)
),
weeks AS (
    SELECT DISTINCT week_start, split FROM weekly_outcomes
),
totals AS (
    SELECT o.week_start, b.segment,
           count(*) AS eligible,
           count(*) FILTER (WHERE o.bought_7d) AS buyers,
           sum(o.items_7d)::BIGINT AS distinct_items,
           sum(o.repeat_items_7d)::BIGINT AS repeat_items,
           sum(o.new_items_7d)::BIGINT AS new_items
    FROM weekly_outcomes AS o
    JOIN bands AS b ON o.recency_days BETWEEN b.first_day AND b.last_day
    GROUP BY o.week_start, b.segment
),
grid AS (
    SELECT w.week_start, w.split, b.segment, b.first_day,
           coalesce(t.eligible, 0) AS eligible,
           coalesce(t.buyers, 0) AS buyers,
           coalesce(t.distinct_items, 0) AS distinct_items,
           coalesce(t.repeat_items, 0) AS repeat_items,
           coalesce(t.new_items, 0) AS new_items
    FROM weeks AS w CROSS JOIN bands AS b
    LEFT JOIN totals AS t ON t.week_start = w.week_start AND t.segment = b.segment
),
rates AS (
    SELECT *,
           eligible - buyers AS non_buyers,
           eligible / nullif(sum(eligible) OVER (PARTITION BY week_start), 0) AS cohort_share,
           buyers / nullif(eligible, 0) AS purchase_rate,
           repeat_items / nullif(distinct_items, 0) AS repeat_share
    FROM grid
),
previous AS (
    SELECT *,
           lag(week_start) OVER by_segment AS prev_week,
           lag(eligible) OVER by_segment AS prev_size,
           lag(purchase_rate) OVER by_segment AS prev_rate,
           lag(repeat_share) OVER by_segment AS prev_share
    FROM rates
    WINDOW by_segment AS (PARTITION BY segment ORDER BY week_start)
)
SELECT week_start, split, segment, eligible, buyers, non_buyers,
       distinct_items, repeat_items, new_items, cohort_share, purchase_rate, repeat_share,
       CASE WHEN week_start - prev_week = 7 THEN eligible - prev_size END AS eligible_change,
       CASE WHEN week_start - prev_week = 7
            THEN 100 * (purchase_rate - prev_rate) END AS purchase_change_pp,
       CASE WHEN week_start - prev_week = 7
            THEN 100 * (repeat_share - prev_share) END AS repeat_change_pp
FROM previous
ORDER BY week_start, first_day;
