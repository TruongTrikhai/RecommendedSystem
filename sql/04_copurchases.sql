-- Each basket has one row per article. Partition by source so all evidence
-- for a directed pair is counted together and the working set stays small.
WITH support AS (
    SELECT a.article_id AS source_id, b.article_id AS neighbor_id, count(*) AS baskets
    FROM basket_items AS a
    JOIN basket_items AS b ON a.basket_id = b.basket_id AND a.article_id <> b.article_id
    WHERE hash(a.article_id) % $parts = $part
    GROUP BY a.article_id, b.article_id
    HAVING count(*) >= $min_baskets
)
SELECT source_id, neighbor_id, baskets
FROM support
QUALIFY row_number() OVER (
    PARTITION BY source_id ORDER BY baskets DESC, neighbor_id ASC
) <= $neighbors_per_item
ORDER BY source_id, baskets DESC, neighbor_id ASC;
