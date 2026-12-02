"""Was the call resolved? Two judges.

OracleJudge  scores against the scenario spec (expected outcome, the order that
             had to be looked up, the facts the answer had to contain). Available
             only in simulation, where the truth is known.
ClaudeJudge  an LLM-as-judge that sees what a real deployment sees: the
             recognized transcript, the reply, tool calls and the help center.
             Calibrate it against the oracle (or human labels) before trusting it.
"""

from __future__ import annotations

import json

import anthropic
from pydantic import BaseModel

from .agents.base import AgentResult
from .text import fact_present, numbers_in

FALLBACK_BETA = "server-side-fallback-2026-07-01"


def oracle(scenario: dict, result: AgentResult, context_text: str) -> dict:
    """Score one call against its spec. `context_text` = help center + caller words."""
    facts = scenario.get("facts") or []
    hit = [f for f in facts if fact_present(f, result.text)]
    if scenario["expect"] == "transfer":
        reason = "ok" if result.outcome == "transfer" else "missed_transfer"
    elif result.outcome == "error":
        reason = "agent_error"
    elif result.outcome == "transfer":
        reason = "unneeded_transfer"
    elif scenario.get("order_id") and scenario["order_id"] not in result.looked_up():
        reason = "wrong_order_lookup" if result.looked_up() else "no_order_lookup"
    elif len(hit) < len(facts):
        reason = "missing_facts"
    else:
        reason = "ok"
    allowed = numbers_in(context_text) | numbers_in(json.dumps([c["output"] for c in result.tool_calls]))
    allowed |= {d for n in allowed for d in n}           # single digits of known numbers
    ungrounded = sorted(numbers_in(result.text) - allowed)
    return {
        "resolved": reason == "ok",
        "reason": reason,
        "facts_hit": len(hit),
        "facts_total": len(facts),
        "grounded": not ungrounded,
        "ungrounded_numbers": " ".join(ungrounded),
    }


VOICE_CAUSES = ("nothing_recognized", "misheard_order_number", "misheard_request")


def attribute_failure(resolved: bool, reason: str, transcript: str, order_id: str | None,
                      heard_order_id: str | None, agent_ok_on_text: bool | None,
                      words_match: bool = False) -> str:
    """Split failures into voice-channel causes and agent causes.

    nothing_recognized / misheard_order_number / misheard_request are the voice
    channel's fault (the agent handles the exact text correctly); agent_gap means
    the agent fails the scenario even on the exact text; agent_brittle means the
    words were recognized correctly but punctuation or casing changed the answer.
    """
    if resolved:
        return "ok"
    if not transcript.strip():
        return "nothing_recognized"
    if order_id and heard_order_id != order_id:
        return "misheard_order_number"
    if agent_ok_on_text is False:
        return "agent_gap"
    if agent_ok_on_text is True:
        return "agent_brittle" if words_match else "misheard_request"
    return reason


class Verdict(BaseModel):
    resolved: bool
    grounded: bool
    rationale: str


JUDGE_PROMPT = """You are grading one turn of a phone support call for Kestrel Outdoor Supply.

The caller's words below are a speech-recognition transcript. The agent could call two tools: lookup_order and transfer_to_human.

Grade two things:
- resolved: true if the agent's reply fully and correctly answers the caller's request using the help center and tool results, or if the agent transferred the caller when the transfer policy requires it. False if it answered the wrong question, gave wrong or incomplete information, transferred without need, or failed to transfer when required.
- grounded: true if every factual claim in the reply is supported by the help center or the tool results.

<help_center>
{kb}
</help_center>

<caller>{caller}</caller>

<tool_calls>{tools}</tool_calls>

<agent_reply>{reply}</agent_reply>
<agent_transferred>{transferred}</agent_transferred>

Keep the rationale to one sentence."""


class ClaudeJudge:
    def __init__(self, kb_text: str, model: str = "claude-opus-5-5", effort: str = "medium",
                 client: anthropic.Anthropic | None = None):
        self.kb_text = kb_text
        self.model = model
        self.effort = effort
        self.client = client or anthropic.Anthropic()

    def grade(self, caller: str, reply: str, tool_calls: list[dict], transferred: bool) -> dict:
        prompt = JUDGE_PROMPT.format(kb=self.kb_text, caller=caller, reply=reply,
                                     tools=json.dumps(tool_calls), transferred=transferred)
        try:
            response = self.client.beta.messages.parse(
                model=self.model,
                max_tokens=4096,
                messages=[{"role": "user", "content": prompt}],
                output_format=Verdict,
                output_config={"effort": self.effort},
                betas=[FALLBACK_BETA],
                fallbacks="default",
            )
        except anthropic.APIStatusError as e:
            return {"judge_error": f"API {e.status_code}: {e.message}"}
        except anthropic.APIConnectionError as e:
            return {"judge_error": f"connection: {e}"}
        if response.stop_reason == "refusal" or response.parsed_output is None:
            return {"judge_error": f"no verdict (stop_reason={response.stop_reason})"}
        v = response.parsed_output
        return {"judge_resolved": v.resolved, "judge_grounded": v.grounded, "judge_rationale": v.rationale}
