-- Why unresolved calls failed, per agent and ASR model.
SELECT
    agent,
    asr_model,
    reason,
    count(*) AS calls,
    count(*) / sum(count(*)) OVER (PARTITION BY agent, asr_model) AS share_of_failures
FROM calls
WHERE NOT resolved
GROUP BY agent, asr_model, reason
ORDER BY agent, asr_model, calls DESC;
