
-- QUERY: Q1
-- Revenue by plan using successful recharges
SELECT
    p.plan_name,
    SUM(r.amount_inr) AS total_revenue,
    ROUND(AVG(r.amount_inr), 2) AS average_recharge,
    COUNT(DISTINCT r.subscriber_id) AS unique_subscribers
FROM recharges r
INNER JOIN subscribers s
    ON r.subscriber_id = s.subscriber_id
INNER JOIN plans p
    ON s.plan_id = p.plan_id
WHERE r.status = 'success'
GROUP BY p.plan_name
ORDER BY total_revenue DESC;

-- QUERY: Q2
-- Subscribers who have never successfully recharged
SELECT
    s.subscriber_id,
    s.city,
    s.tenure_months,
    s.plan_id
FROM subscribers s
LEFT JOIN recharges r
    ON s.subscriber_id = r.subscriber_id
    AND r.status = 'success'
WHERE r.recharge_id IS NULL
ORDER BY s.subscriber_id;

-- QUERY: Q3
-- Rank subscribers by successful recharge amount within each city
WITH subscriber_revenue AS (
    SELECT
        s.subscriber_id,
        s.city,
        COALESCE(SUM(r.amount_inr), 0) AS total_recharge
    FROM subscribers s
    LEFT JOIN recharges r
        ON s.subscriber_id = r.subscriber_id
        AND r.status = 'success'
    GROUP BY s.subscriber_id, s.city
),
ranked_subscribers AS (
    SELECT
        subscriber_id,
        city,
        total_recharge,
        RANK() OVER (
            PARTITION BY city
            ORDER BY total_recharge DESC
        ) AS rank_value,
        DENSE_RANK() OVER (
            PARTITION BY city
            ORDER BY total_recharge DESC
        ) AS dense_rank_value,
        ROW_NUMBER() OVER (
            PARTITION BY city
            ORDER BY total_recharge DESC, subscriber_id
        ) AS row_number_value
    FROM subscriber_revenue
)
SELECT *
FROM ranked_subscribers
ORDER BY city, rank_value, subscriber_id;

-- QUERY: Q4
-- Running successful recharge total for subscriber TP00010
SELECT
    subscriber_id,
    recharge_id,
    recharge_date,
    amount_inr,
    SUM(amount_inr) OVER (
        PARTITION BY subscriber_id
        ORDER BY recharge_date, recharge_id
        ROWS BETWEEN UNBOUNDED PRECEDING AND CURRENT ROW
    ) AS running_total
FROM recharges
WHERE subscriber_id = 'TP00010'
  AND status = 'success'
ORDER BY recharge_date, recharge_id;
