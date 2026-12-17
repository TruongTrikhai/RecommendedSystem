-- Count shoppers, including nonbuyers in the upcoming week, once per article.
-- Age is a static profile attribute. Missing ages do not enter a peer group.
WITH shoppers AS (
    SELECT DISTINCT customer_id, article_id
    FROM development
    WHERE t_dat >= $recent AND t_dat < $cutoff
),
counts AS (
    SELECT age_band, article_id, count(*) AS buyers
    FROM shoppers JOIN age_bands USING (customer_id)
    WHERE age_band IS NOT NULL
    GROUP BY age_band, article_id
)
SELECT age_band, article_id, buyers
FROM counts
QUALIFY row_number() OVER (
    PARTITION BY age_band ORDER BY buyers DESC, article_id
) <= $depth
ORDER BY age_band, buyers DESC, article_id;
