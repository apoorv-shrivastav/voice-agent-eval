"""Run an experiment grid: caller voice x phone channel x ASR model x agent.

Pipeline per simulated call:
  scenario text -> caller TTS -> phone channel (noise, 8 kHz, mu-law) -> ASR
  -> agent (tools + help center) -> agent TTS (first sentence) -> judge
"""

from __future__ import annotations

import json
import platform
import time
from datetime import datetime, timezone
from pathlib import Path

import duckdb
import numpy as np
import pandas as pd
import soundfile as sf
import yaml

from . import __version__
from .agents.base import AgentResult
from .agents.rules import RulesAgent
from .asr import transcribe
from .channel import Channel, apply
from .judge import ClaudeJudge, attribute_failure, oracle
from .kb import kb_as_text, load_kb
from .models import download
from .tools import OrderSystem
from .text import extract_order_id, first_sentence, wer
from .tts import Voice, synthesize


def load_config(path: str | Path) -> dict:
    cfg = yaml.safe_load(Path(path).read_text())
    cfg.setdefault("name", Path(path).stem)
    cfg.setdefault("noise_seeds", 1)
    cfg.setdefault("endpointing_ms", 500)
    cfg.setdefault("agent_voice", "piper-amy")
    cfg.setdefault("judge", "oracle")
    cfg.setdefault("reuse_identical_transcripts", True)
    return cfg


def load_scenarios(data_dir: Path, limit: int | None = None) -> tuple[list[dict], str]:
    doc = yaml.safe_load((data_dir / "scenarios.yaml").read_text())
    scenarios = doc["scenarios"]
    if limit:
        # Keep the intent mix: take scenarios round-robin across intents.
        by_intent: dict[str, list[dict]] = {}
        for s in scenarios:
            by_intent.setdefault(s["intent"], []).append(s)
        picked: list[dict] = []
        while len(picked) < min(limit, len(scenarios)):
            for group in by_intent.values():
                if group and len(picked) < limit:
                    picked.append(group.pop(0))
        scenarios = picked
    return scenarios, str(doc.get("as_of", ""))


def models_for(cfg: dict) -> list[str]:
    voices = [Voice.parse(v).model for v in cfg["callers"] + [cfg["agent_voice"]]]
    return sorted(set(voices + list(cfg["asr"])))


def build_agents(cfg: dict, articles, orders: OrderSystem, as_of: str) -> list:
    agents = []
    for spec in cfg["agents"]:
        kind = spec.get("type", "rules")
        if kind == "rules":
            agents.append(RulesAgent(articles, orders, name=spec.get("name", "rules"),
                                     digit_homophones=bool(spec.get("digit_homophones", False))))
        elif kind == "claude":
            from .agents.claude import ClaudeAgent
            agents.append(ClaudeAgent(articles, orders, model=spec.get("model", "claude-opus-5-5"),
                                      effort=spec.get("effort", "low"), as_of=as_of,
                                      name=spec.get("name")))
        else:
            raise ValueError(f"unknown agent type {kind!r}")
    return agents


def _caller_audio(text: str, voice: Voice, path: Path) -> tuple[np.ndarray, int]:
    if path.exists():
        samples, sr = sf.read(path, dtype="float32")
        return samples, sr
    speech = synthesize(text, voice)
    path.parent.mkdir(parents=True, exist_ok=True)
    sf.write(path, speech.samples, speech.sample_rate)
    return speech.samples, speech.sample_rate


def run(config_path: str | Path, out_dir: str | Path | None = None, limit: int | None = None,
        log=print) -> Path:
    cfg = load_config(config_path)
    data_dir = Path(cfg["data"])
    articles = load_kb(data_dir / "kb")
    orders = OrderSystem(data_dir / "orders.csv")
    scenarios, as_of = load_scenarios(data_dir, limit or cfg.get("limit"))
    callers = [Voice.parse(v) for v in cfg["callers"]]
    channels = [Channel(**c) for c in cfg["channels"]]
    agent_voice = Voice.parse(cfg["agent_voice"])
    agents = build_agents(cfg, articles, orders, as_of)
    kb_text = kb_as_text(articles)
    judge = ClaudeJudge(kb_text, model=cfg.get("judge_model", "claude-opus-5-5")) \
        if cfg["judge"] == "claude" else None

    stamp = datetime.now(timezone.utc).strftime("%Y%m%d-%H%M%S")
    out = Path(out_dir or f"runs/{cfg['name']}-{stamp}")
    out.mkdir(parents=True, exist_ok=True)
    cache = Path(cfg.get("cache_dir", "runs/cache"))

    for m in models_for(cfg):
        download(m)

    total = sum(len(scenarios) * len(callers) * len(cfg["asr"]) * (cfg["noise_seeds"] if c.noisy else 1)
                for c in channels)
    log(f"{len(scenarios)} scenarios x {len(callers)} caller voices x {len(channels)} channels x "
        f"{len(cfg['asr'])} ASR models = {total} recognized calls, each answered by {len(agents)} agent(s)")

    # Text-only ceiling: each agent answers the exact scenario text (no speech in the loop).
    ceiling = []
    for agent in agents:
        for sc in scenarios:
            res = agent.respond(sc["text"])
            v = oracle(sc, res, kb_text + " " + sc["text"])
            ceiling.append({"agent": agent.name, "scenario_id": sc["id"], "intent": sc["intent"],
                            "resolved": v["resolved"], "reason": v["reason"], "response": res.text})
    ceiling_df = pd.DataFrame(ceiling)
    ceiling_ok = {(r.agent, r.scenario_id): bool(r.resolved) for r in ceiling_df.itertuples()}
    for agent in agents:
        c = ceiling_df[ceiling_df.agent == agent.name]
        log(f"  text-only ceiling for {agent.name}: {c.resolved.mean():.1%} of {len(c)} scenarios")

    tts_first: dict[str, float] = {}
    agent_memo: dict[tuple[str, str], AgentResult] = {}
    judge_memo: dict[tuple, dict] = {}
    rows: list[dict] = []
    done, t0 = 0, time.perf_counter()

    for voice in callers:
        for sc in scenarios:
            samples, sr = _caller_audio(sc["text"], voice, cache / "tts" / voice.name.replace(":", "_") / f"{sc['id']}.wav")
            for ch in channels:
                for seed in range(cfg["noise_seeds"] if ch.noisy else 1):
                    audio, audio_sr = apply(samples, sr, ch, seed=seed)
                    for asr_model in cfg["asr"]:
                        tr = transcribe(audio, audio_sr, asr_model)
                        heard_id = extract_order_id(tr.text)
                        base = {
                            "scenario_id": sc["id"], "intent": sc["intent"], "expect": sc["expect"],
                            "caller_voice": voice.name, "channel": ch.name, "snr_db": ch.snr_db,
                            "seed": seed, "asr_model": asr_model, "reference": sc["text"],
                            "transcript": tr.text, "wer": wer(sc["text"], tr.text),
                            "order_id": sc.get("order_id"), "heard_order_id": heard_id,
                            "entity_correct": (heard_id == sc["order_id"]) if sc.get("order_id") else None,
                            "audio_s": tr.audio_s, "asr_s": tr.decode_s,
                        }
                        for agent in agents:
                            key = (agent.name, tr.text)
                            cached = cfg["reuse_identical_transcripts"] and key in agent_memo
                            res = agent_memo[key] if cached else agent.respond(tr.text)
                            agent_memo[key] = res
                            spoken = first_sentence(res.text) or res.text
                            if spoken not in tts_first:
                                tts_first[spoken] = synthesize(spoken, agent_voice).first_audio_s
                            verdict = oracle(sc, res, kb_text + " " + tr.text)
                            row = {
                                "call_id": f"{sc['id']}|{voice.name}|{ch.name}|{seed}|{asr_model}|{agent.name}",
                                **base, "agent": agent.name, "agent_model": res.model,
                                "response": res.text, "outcome": res.outcome,
                                "tool_calls": json.dumps(res.tool_calls), "agent_error": res.error,
                                "agent_ttft_s": res.ttft_s, "agent_total_s": res.total_s,
                                "input_tokens": res.input_tokens, "output_tokens": res.output_tokens,
                                "agent_cached": cached, "tts_first_s": tts_first[spoken],
                                "endpoint_s": cfg["endpointing_ms"] / 1000,
                                **verdict,
                            }
                            row["ttfa_s"] = row["endpoint_s"] + row["asr_s"] + row["agent_ttft_s"] + row["tts_first_s"]
                            row["root_cause"] = verdict["reason"]          # what the oracle saw
                            row["reason"] = attribute_failure(verdict["resolved"], verdict["reason"], tr.text,
                                                              sc.get("order_id"), heard_id,
                                                              ceiling_ok.get((agent.name, sc["id"])),
                                                              words_match=base["wer"] == 0)
                            if judge is not None:
                                jkey = (tr.text, res.text, res.outcome)
                                if jkey not in judge_memo:
                                    judge_memo[jkey] = judge.grade(tr.text, res.text, res.tool_calls,
                                                                   res.outcome == "transfer")
                                row.update(judge_memo[jkey])
                            rows.append(row)
                        done += 1
                        if done % 100 == 0 or done == total:
                            rate = done / (time.perf_counter() - t0)
                            log(f"  {done}/{total} calls  ({rate:.1f}/s, ~{(total - done) / rate / 60:.1f} min left)")

    df = pd.DataFrame(rows)
    with duckdb.connect(str(out / "results.duckdb")) as con:
        con.execute("CREATE OR REPLACE TABLE calls AS SELECT * FROM df")
        con.execute("CREATE OR REPLACE TABLE ceiling AS SELECT * FROM ceiling_df")
    df.to_csv(out / "calls.csv", index=False)
    meta = {"config": cfg, "version": __version__, "created_utc": stamp, "python": platform.python_version(),
            "machine": platform.machine(), "scenarios": len(scenarios), "rows": len(df)}
    (out / "run.json").write_text(json.dumps(meta, indent=2, default=str))
    log(f"wrote {len(df)} rows to {out}/results.duckdb")
    return out
