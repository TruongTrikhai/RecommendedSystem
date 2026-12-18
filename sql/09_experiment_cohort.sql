-- One row per first signed-in visit. All intervals use elapsed UTC hours.
-- Keep orders independent of display events and reduce both feeds before joining.
WITH enrolled AS (
    SELECT *, assigned_at + INTERVAL '168 hours' AS followup_end
    FROM assignments
    WHERE experiment_id = $experiment_id
),
display_flags AS (
    SELECT a.customer_key,
           min(d.requested_at) AS first_attempt,
           bool_or(d.visible_at < a.followup_end) AS exposed,
           bool_or(c.clicked_at < a.followup_end) AS clicked,
           bool_or(d.requested_at < a.assigned_at
                OR d.policy_version <> a.policy_version
                OR (c.click_id IS NOT NULL AND
                   (d.visible_at IS NULL OR c.clicked_at < d.visible_at))) AS invalid_event
    FROM enrolled AS a
    JOIN deliveries AS d USING (experiment_id, customer_key)
    LEFT JOIN list_clicks AS c USING (experiment_id, request_id)
    GROUP BY a.customer_key
),
buyers AS (
    SELECT DISTINCT a.customer_key
    FROM enrolled AS a
    JOIN paid_orders AS o ON o.customer_key = a.customer_key
                         AND o.paid_at >= a.assigned_at
                         AND o.paid_at < a.followup_end
)
SELECT e.customer_key, e.opened_at,
       coalesce(e.last_paid_at >= e.opened_at - INTERVAL '2160 hours', false) AS eligible,
       CASE
           WHEN e.last_paid_at >= e.opened_at - INTERVAL '168 hours' THEN '1-7'
           WHEN e.last_paid_at >= e.opened_at - INTERVAL '720 hours' THEN '8-30'
           WHEN e.last_paid_at >= e.opened_at - INTERVAL '2160 hours' THEN '31-90'
       END AS recency_group,
       a.arm, a.assigned_at, a.followup_end,
       d.status AS first_status, d.latency_ms AS first_latency_ms,
       coalesce(f.invalid_event OR d.requested_at <> f.first_attempt
                OR d.requested_at >= a.followup_end, false) AS invalid_event,
       coalesce(f.exposed, false) AS exposed,
       coalesce(f.clicked, false) AS clicked,
       b.customer_key IS NOT NULL AS bought
FROM homepage_entries AS e
LEFT JOIN enrolled AS a USING (experiment_id, customer_key)
LEFT JOIN deliveries AS d ON d.experiment_id = a.experiment_id
                          AND d.customer_key = a.customer_key
                          AND d.request_id = a.first_request_id
LEFT JOIN display_flags AS f ON f.customer_key = e.customer_key
LEFT JOIN buyers AS b ON b.customer_key = e.customer_key
WHERE e.experiment_id = $experiment_id;
