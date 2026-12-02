# voice-agent-eval

**An evaluation harness for phone AI agents: simulated support calls in, a deployment-health readout out.**

A voice agent can fail in ways a chat agent never sees. The caller's words go through a noisy phone line and a speech recognizer before the agent reads them, and a single misheard digit in an order number fails the whole call. This harness measures that end to end. It answers the questions a forward-deployed data scientist gets from a customer:

- What share of calls does the agent actually resolve on real phone lines, with a confidence interval?
- Is configuration B really better than A, or is it noise?
- Why do calls fail, and which fix is worth the most?
- How long does the caller wait, and which stage is to blame?
- Can an LLM judge be trusted to score calls when nobody labels them?

Everything runs locally on a CPU with open models, and the offline demo needs no API key.

```text
scenario text ─► caller voice (TTS) ─► phone line ─► speech recognition ─► agent ─► reply voice (TTS)
                 Piper, 3 voices       noise, 8 kHz,   Whisper / Moonshine /  tools +     first-audio
                                       mu-law codec    Parakeet               help center  latency
                                                                                  │
                                                     judge (oracle or Claude) ◄───┘
                                                                │
                                         DuckDB ─► SQL ─► statistics ─► readout + charts
```

## Results from the offline demo

4,536 scored calls: 42 scenarios × 3 caller voices × 4 line conditions (2 noise draws on the noisy ones) × 3 speech recognizers × 2 agents, on a 4-core CPU. Full readout: [`docs/sample-run/report.md`](docs/sample-run/report.md).

![Resolution rate by recognizer and line quality](docs/sample-run/resolution_rules-digits.png)

| Recognizer | Resolved, all phone lines | Resolved, loud noise (5 dB) | WER, loud noise | Order no. heard right, loud noise | Median wait |
| --- | --- | --- | --- | --- | --- |
| NVIDIA Parakeet TDT 0.6B | **92.5%** | **90.1%** | 8.0% | 96.9% | 0.93 s |
| Whisper tiny.en | 81.6% | 67.9% | 27.1% | 66.7% | 0.89 s |
| Moonshine tiny | 81.6% | 69.4% | 25.7% | 71.9% | 0.80 s |

What the readout found (agent `rules-digits`):

- **The recognizer choice is worth about 11 points, and it's real.** On identical phone calls, Parakeet resolves 11.0 points more than Moonshine (95% cluster-bootstrap CI +6.0 to +15.7; exact McNemar p < 10⁻¹²). It costs about 0.13 s of extra wait.
- **Most failures are the voice channel's fault, not the agent's.** On the exact scenario text the agent resolves 95.2%. On phone lines that drops to 92.5% with the best recognizer and 81.6% with the worst. In 70% of its failed phone calls the agent would have handled the exact words correctly. For example, "a charge I didn't make" was heard as "a charge I didn't face", so the agent missed a required fraud transfer.
- **Digits are the weak spot.** Under loud noise the small recognizers get all five digits of an order number right only 67–72% of the time. "4 8 2 1 3" becomes "for 8213" or "for a 2-1 freeze". Mapping digit homophones before lookup (the `rules-digits` agent) lifts address-change calls from 82.8% to 87.8%. A read-back confirmation turn is the next fix.
- **Reliability tracks robustness.** Replaying each noisy call with a fresh noise draw, Parakeet resolves 90.9% of calls on both tries (pass^2), vs 72% for the small models.
- **Endpointing dominates latency.** Of a 0.93 s median wait, 0.50 s is the endpointing silence threshold, 0.28 s is recognition and 0.15 s is the first sentence of reply audio. Piper reaches first audio in 0.12–0.16 s on this CPU; Kokoro takes 4.2 s (real-time factor ~1.0), so it needs a GPU on a phone line.
- **A live A/B test needs about 295 calls per arm** to detect a 5-point lift from a 92.5% baseline (80% power, α = 0.05).

![Latency breakdown by stage](docs/sample-run/latency.png)


## Quick start

```bash
make setup     # virtualenv + install
make models    # ~900 MB of open speech models from the sherpa-onnx GitHub releases
make quick     # ~1 minute smoke test
make demo      # the full offline demo (~15 min on a 4-core laptop CPU)
```

Each run writes `runs/<name>/`: `results.duckdb` (one row per scored call), `calls.csv`, `run.json` (the config and versions), `report.md` and the charts.

Commands:

```bash
vae run --config configs/demo.yaml          # simulate, score and report
vae report runs/demo                        # rebuild the readout
vae judge runs/demo                         # add Claude LLM-as-judge verdicts (needs ANTHROPIC_API_KEY)
vae label runs/demo -n 50                   # hand-label calls to calibrate any judge
vae report runs/demo --labels runs/demo/labels.csv
vae bench piper-amy kokoro:3                # TTS time-to-first-audio on your machine
```

## What's in it

| Piece | What it does | Where |
| --- | --- | --- |
| Test customer | A fictional outdoor retailer: 10 help-center articles, an order system, 42 call scenarios across 10 request types (5 must be transferred to a person) | `data/kestrel/` |
| Caller voices | Piper voices (US female, US male, British male) read each scenario | `vae/tts.py` |
| Phone line | Background noise at a set signal-to-noise ratio, 300–3400 Hz band, 8 kHz sampling, G.711 mu-law codec | `vae/channel.py` |
| Speech recognition | Whisper tiny.en, Moonshine tiny, NVIDIA Parakeet TDT 0.6B (all open, via sherpa-onnx) | `vae/asr.py` |
| Agents | `rules`: an offline retrieval + template baseline. `rules-digits`: the same plus a fix for digit homophones. `claude`: Claude with order-lookup and transfer tools, streamed to measure time to first token | `vae/agents/` |
| Judges | Oracle: scores against the scenario spec (outcome, order lookup, required facts, ungrounded numbers). Claude judge: sees only what a live deployment sees, so it can be calibrated against the oracle | `vae/judge.py` |
| Statistics | Wilson intervals, cluster bootstrap (calls from one scenario aren't independent), exact McNemar for paired comparisons, pass^k, Cohen's kappa, A/B sample sizes | `vae/stats.py` |
| Analysis | Plain SQL over DuckDB | `sql/` |
| Readout | Headline, resolution by recognizer and line quality, paired tests, reliability, latency by stage, failure root causes, weakest request types, recommendations, A/B sizing | `vae/report.py` |

## Metrics

| Metric | Definition |
| --- | --- |
| Resolution rate | Share of calls where the agent did the right thing: answered with every required fact, looked up the right order, or transferred when policy requires it |
| Word error rate (WER) | (substitutions + deletions + insertions) / words, after normalizing numbers and punctuation so "48213" and "four eight two one three" match |
| Order number heard right | Share of order calls where the recognizer got all five digits right; this matters far more than WER |
| Time to first audio | Endpointing silence + speech recognition + agent's first token + first sentence of reply audio |
| pass^k / pass@k | Share of calls resolved on every one / at least one of k independent noise draws |
| Groundedness | No number in the reply that isn't in the help center, the tool results or the caller's words |
| Root cause | Misheard order number, nothing recognized, unneeded transfer, missed transfer, missing facts, wrong or no order lookup, agent error |

## Comparing Claude models

`configs/claude.yaml` runs the offline baseline next to Claude Opus 5.5 and Claude Haiku 5.5 (effort `low` for voice latency) behind the same voice pipeline, and grades every call with a Claude judge as well as the oracle. The agent streams each turn, so the readout shows each model's time to first token, tokens per call and resolution side by side. The judge-calibration table shows where an LLM judge that reads transcripts disagrees with the truth. A judge can't hear that the caller said 4 8 2 1 3 when the transcript says "for 8213".

```bash
export ANTHROPIC_API_KEY=...   # or: ant auth login
make claude
```

Identical transcripts are answered once and reused, so a run costs far less than one API call per row. Requests use server-side refusal fallbacks (`fallbacks: "default"`). The Claude agent is unit-tested against a fake client (`tests/test_agents.py`).

## Adding your own customer or agent

- **Customer:** copy `data/kestrel/`, then edit the help-center articles (Markdown with a small header), `orders.csv` and `scenarios.yaml`. Each scenario lists the caller's words, the expected outcome, the order number if any, and the facts a correct answer must contain (`"a|b"` means either wording counts).
- **Agent:** anything with `respond(transcript) -> AgentResult` (see `vae/agents/base.py`). Register it in `build_agents` in `vae/runner.py`.
- **Line conditions and recognizers:** edit the config's `channels` and `asr` lists. Models are listed in `vae/models.py`.

## Limitations

- Calls are single-turn: no clarifying questions, barge-in or call-level resolution yet.
- Synthetic voices are cleaner and more uniform than real callers, so real-world error rates will be higher. Treat the numbers as relative comparisons.
- Recognition runs offline on whole utterances. A streaming recognizer adds less delay after the caller stops.
- Latency is measured on the machine you run it on.
- `sherpa-onnx` is pinned below 2.0, because 2.x removed the built-in phonemizer the Piper and Kokoro voices need.

## License

MIT. The speech models keep their own licenses (Whisper: MIT; Moonshine: MIT; Parakeet: CC-BY-4.0; Piper voices and Kokoro: see each model's card in `models/`).
