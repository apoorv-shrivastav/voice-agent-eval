"""A voice agent backed by Claude (Anthropic API), with order lookup and transfer tools.

Streams every turn so the harness can measure time to first speakable token,
which is what a caller actually waits for. Requires ANTHROPIC_API_KEY (or an
`ant auth login` profile).
"""

from __future__ import annotations

import json
import time

import anthropic

from ..kb import Article, kb_as_text
from ..tools import TOOLS_SPEC, OrderSystem
from .base import AgentResult

FALLBACK_BETA = "server-side-fallback-2026-07-01"
TRANSFER_LINE = "Let me connect you with a specialist who can help with that."

SYSTEM = """You are the phone support agent for Kestrel Outdoor Supply, speaking with a caller on a live phone call. Your words are converted to speech.

How to speak:
- Answer in one to three short sentences. No lists, markdown, links or emojis.
- Say numbers the way a person would, and read order numbers digit by digit.

What you know:
- Answer only from the help center below and from tool results. If the help center doesn't cover the question, say so briefly and offer to transfer the caller.
- For anything about a specific order, call lookup_order with the caller's 5-digit order number. The caller's words come from speech recognition and can contain errors, especially in numbers. If no order is found, ask the caller to repeat the number.
- Follow the transfer policy in the help center: call transfer_to_human when it applies, after one short sentence telling the caller you're connecting them.

Today's date is {as_of}.

<help_center>
{kb}
</help_center>"""


def _valid_input(name: str, args: object) -> bool:
    """Eager input streaming skips server-side validation, so check inputs here."""
    if not isinstance(args, dict):
        return False
    key = {"lookup_order": "order_id", "transfer_to_human": "reason"}.get(name)
    return key is not None and isinstance(args.get(key), str)


class ClaudeAgent:
    def __init__(self, articles: list[Article], orders: OrderSystem, *, model: str = "claude-opus-5-5",
                 effort: str = "low", as_of: str = "", name: str | None = None, max_turns: int = 3,
                 client: anthropic.Anthropic | None = None):
        self.name = name or model
        self.model = model
        self.effort = effort
        self.orders = orders
        self.max_turns = max_turns
        self.client = client or anthropic.Anthropic()
        self.system = SYSTEM.format(as_of=as_of, kb=kb_as_text(articles))
        self.tools = [{**t, "eager_input_streaming": True} for t in TOOLS_SPEC]

    def respond(self, transcript: str) -> AgentResult:
        start = time.perf_counter()
        result = AgentResult(text="", outcome="answer", model=self.model)
        spoken: list[str] = []
        messages: list[dict] = [{"role": "user", "content": transcript}]
        try:
            for _ in range(self.max_turns):
                response = self._turn(messages, start, result)
                result.input_tokens += response.usage.input_tokens
                result.output_tokens += response.usage.output_tokens
                result.model = response.model
                spoken += [b.text for b in response.content if b.type == "text" and b.text.strip()]
                if response.stop_reason == "refusal":
                    result.outcome, result.error = "error", "refusal"
                    break
                tool_uses = [b for b in response.content if b.type == "tool_use"]
                if not tool_uses:
                    break
                if response.stop_reason == "max_tokens":
                    result.outcome, result.error = "error", "tool input truncated"
                    break
                results, transferred = self._run_tools(tool_uses, result)
                if transferred:
                    result.outcome = "transfer"
                    break
                messages.append({"role": "assistant", "content": response.content})
                messages.append({"role": "user", "content": results})
        except anthropic.APIStatusError as e:
            result.outcome, result.error = "error", f"API {e.status_code}: {e.message}"
        except anthropic.APIConnectionError as e:
            result.outcome, result.error = "error", f"connection: {e}"
        result.text = " ".join(spoken).strip()
        if result.outcome == "transfer" and not result.text:
            result.text = TRANSFER_LINE
        result.total_s = time.perf_counter() - start
        if not result.ttft_s:
            result.ttft_s = result.total_s
        return result

    def _turn(self, messages: list[dict], start: float, result: AgentResult):
        with self.client.beta.messages.stream(
            model=self.model,
            max_tokens=4096,
            system=self.system,
            tools=self.tools,
            messages=messages,
            output_config={"effort": self.effort},
            betas=[FALLBACK_BETA],
            fallbacks="default",
        ) as stream:
            for event in stream:
                if event.type == "text" and event.text.strip() and not result.ttft_s:
                    result.ttft_s = time.perf_counter() - start
            return stream.get_final_message()

    def _run_tools(self, tool_uses, result: AgentResult) -> tuple[list[dict], bool]:
        results, transferred = [], False
        for block in tool_uses:
            args = block.input
            if not _valid_input(block.name, args):
                results.append({"type": "tool_result", "tool_use_id": block.id, "is_error": True,
                                "content": json.dumps({"INVALID_JSON": json.dumps(args)})})
                continue
            if block.name == "transfer_to_human":
                output: object = "Transferring the caller now."
                transferred = True
            else:
                output = self.orders.lookup(args["order_id"])
            result.tool_calls.append({"name": block.name, "input": dict(args), "output": output})
            results.append({"type": "tool_result", "tool_use_id": block.id, "content": json.dumps(output)})
        return results, transferred
