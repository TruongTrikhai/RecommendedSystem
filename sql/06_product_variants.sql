-- A shared product code is insufficient for eligibility. Require an observed
-- sale in the history window and order siblings by distinct buyer counts.
WITH activity AS (
    SELECT article_id, customer_id, max(t_dat) AS last_day
    FROM development
    WHERE t_dat >= $start AND t_dat < $cutoff
    GROUP BY article_id, customer_id
),
popularity AS (
    SELECT article_id, count(*) AS buyers,
           count(*) FILTER (WHERE last_day >= $recent) AS recent_buyers
    FROM activity GROUP BY article_id
)
SELECT product_code, article_id
FROM popularity JOIN articles USING (article_id)
WHERE nullif(trim(product_code), '') IS NOT NULL
ORDER BY product_code, recent_buyers DESC, buyers DESC, article_id;
