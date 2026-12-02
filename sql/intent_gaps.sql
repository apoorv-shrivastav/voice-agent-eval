-- Which kinds of request fail most on phone lines, and the most common reason.
WITH phone AS (
    SELECT * FROM calls WHERE channel <> 'clean'
),
reasons AS (
    SELECT agent, intent, reason, count(*) AS n,
           row_number() OVER (PARTITION BY agent, intent ORDER BY count(*) DESC) AS rk
    FROM phone WHERE NOT resolved
    GROUP BY agent, intent, reason
)
SELECT
    p.agent,
    p.intent,
    count(*)                    AS calls,
    avg(p.resolved::INT)        AS resolution_rate,
    sum((NOT p.resolved)::INT)  AS failures,
    any_value(r.reason)         AS top_reason
FROM phone p
LEFT JOIN reasons r ON r.agent = p.agent AND r.intent = p.intent AND r.rk = 1
GROUP BY p.agent, p.intent
ORDER BY failures DESC, p.intent;
