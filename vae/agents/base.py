"""What every agent returns, so the harness can score any implementation the same way."""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Protocol


@dataclass
class AgentResult:
    text: str                          # what the agent says to the caller
    outcome: str                       # "answer" | "transfer" | "error"
    tool_calls: list[dict] = field(default_factory=list)   # {"name", "input", "output"}
    ttft_s: float = 0.0                # time to the first speakable text
    total_s: float = 0.0
    model: str = ""
    input_tokens: int = 0
    output_tokens: int = 0
    error: str = ""

    def looked_up(self) -> list[str]:
        return [str(c["input"].get("order_id", "")) for c in self.tool_calls if c["name"] == "lookup_order"]


class Agent(Protocol):
    name: str

    def respond(self, transcript: str) -> AgentResult: ...


def spell_digits(s: str) -> str:
    """'48213' -> '4 8 2 1 3', the way a voice agent should read an order number."""
    return " ".join(s)
