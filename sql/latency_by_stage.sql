-- Median time spent in each stage before the caller hears the first word of the reply.
SELECT
    agent,
    asr_model,
    median(endpoint_s)              AS endpoint_s,
    median(asr_s)                   AS asr_s,
    median(agent_ttft_s)            AS agent_s,
    median(tts_first_s)             AS tts_s,
    quantile_cont(ttfa_s, 0.5)      AS ttfa_p50_s,
    quantile_cont(ttfa_s, 0.95)     AS ttfa_p95_s,
    avg(asr_s / audio_s)            AS asr_real_time_factor
FROM calls
GROUP BY agent, asr_model
ORDER BY agent, asr_model;
