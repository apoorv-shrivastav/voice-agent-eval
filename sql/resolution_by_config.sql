-- Resolution, recognition quality and latency for every agent x ASR model x channel.
SELECT
    agent,
    asr_model,
    channel,
    count(*)                                              AS calls,
    sum(resolved::INT)                                    AS resolved,
    avg(resolved::INT)                                    AS resolution_rate,
    avg(wer)                                              AS mean_wer,
    avg(entity_correct::INT) FILTER (WHERE order_id IS NOT NULL) AS order_id_accuracy,
    quantile_cont(ttfa_s, 0.5)                            AS ttfa_p50_s,
    quantile_cont(ttfa_s, 0.95)                           AS ttfa_p95_s
FROM calls
GROUP BY agent, asr_model, channel
ORDER BY agent, asr_model, channel;
