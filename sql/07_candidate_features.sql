-- history_events is already bounded to [cutoff - 90 days, cutoff).
-- Item statistics use every historical shopper, including future nonbuyers.
CREATE OR REPLACE TEMP TABLE item_stats AS
SELECT article_id,
       count(DISTINCT customer_id) AS buyers_90d,
       count(DISTINCT customer_id) FILTER (WHERE in_recent_window) AS buyers_7d,
       min(days_ago) AS item_recency_days,
       round(avg(price), 10) AS mean_price
FROM history_events
GROUP BY article_id;

-- Restrict only the personalized aggregates to the requested scoring cohort.
-- Keep the observed transaction weights for price. Frequency counts days.
CREATE OR REPLACE TEMP TABLE buyer_events AS
SELECT h.* FROM history_events h SEMI JOIN cohort USING (customer_id);

CREATE OR REPLACE TEMP TABLE buyer_stats AS
SELECT customer_id, count(DISTINCT t_dat) AS buyer_days_90d,
       min(days_ago) AS buyer_recency_days, round(avg(price), 10) AS mean_price
FROM buyer_events
GROUP BY customer_id;

CREATE OR REPLACE TEMP TABLE pair_stats AS
SELECT customer_id, article_id, count(DISTINCT t_dat) AS pair_days_90d,
       min(days_ago) AS pair_recency_days
FROM buyer_events
GROUP BY customer_id, article_id;

DROP TABLE buyer_events;
DROP TABLE history_events;
