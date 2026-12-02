"""An offline baseline agent: retrieval + templates, no LLM, no API key.

It stands in for a small, fast model. It is deliberately simple so that its
failures come from the voice channel (misheard order numbers, garbled intent)
rather than from generation, which makes ASR effects easy to see.
"""

from __future__ import annotations

import re
import time

from ..kb import Article, Retriever
from ..text import extract_order_id
from ..tools import OrderSystem
from .base import AgentResult, spell_digits

ESCALATE = re.compile(
    r"\b(real person|a person|human|representative|someone|manager|supervisor|"
    r"didn'?t make|did not make|don'?t recognize|do not recognize|unauthori[sz]ed|fraud|"
    r"used my account|stolen|injur\w*|hurt|burn\w*|fire|leak\w*|safety|recall|hospital)\b",
    re.I,
)
ORDER_WORDS = re.compile(r"\b(order|package|track\w*|ship\w*|arriv\w*|deliver\w*)\b", re.I)
ADDRESS_WORDS = re.compile(r"\b(address|street|moved|office|send (it|order|my order)?\s*\w* to)\b", re.I)

TRANSFER_LINE = "I'm going to connect you with a specialist who can help with that right away."


class RulesAgent:
    def __init__(self, articles: list[Article], orders: OrderSystem, name: str = "rules",
                 min_score: float = 0.08, digit_homophones: bool = False):
        self.name = name
        self.digit_homophones = digit_homophones
        self.retriever = Retriever(articles)
        self.orders = orders
        self.min_score = min_score

    def respond(self, transcript: str) -> AgentResult:
        start = time.perf_counter()
        result = self._respond(transcript)
        result.total_s = result.ttft_s = time.perf_counter() - start
        result.model = "rules"
        return result

    def _respond(self, transcript: str) -> AgentResult:
        if ESCALATE.search(transcript):
            return AgentResult(TRANSFER_LINE, "transfer",
                               [{"name": "transfer_to_human", "input": {"reason": "policy"}, "output": "ok"}])
        article, score = self.retriever.search(transcript, k=1)[0]
        wants_order = article.tool == "lookup_order" or (
            ORDER_WORDS.search(transcript) and self._order_id(transcript))
        if wants_order:
            return self._order(transcript, address=bool(ADDRESS_WORDS.search(transcript)))
        if score < self.min_score:
            return AgentResult("I'm not sure I can help with that. Let me connect you with a specialist.",
                               "transfer", [{"name": "transfer_to_human", "input": {"reason": "low confidence"},
                                             "output": "ok"}])
        return AgentResult(" ".join(self.retriever.best_sentences(article, transcript, n=2)), "answer")

    def _order_id(self, transcript: str) -> str | None:
        return extract_order_id(transcript, homophones=self.digit_homophones)

    def _order(self, transcript: str, address: bool) -> AgentResult:
        oid = self._order_id(transcript)
        if not oid:
            return AgentResult("I can check that for you. What's your 5-digit order number?", "answer")
        info = self.orders.lookup(oid)
        calls = [{"name": "lookup_order", "input": {"order_id": oid}, "output": info}]
        if "error" in info:
            return AgentResult(f"I couldn't find an order with the number {spell_digits(oid)}. "
                               "Could you read it to me again?", "answer", calls)
        status, carrier = info["status"], info.get("carrier", "the carrier")
        spoken = spell_digits(oid)
        if address:
            text = {
                "processing": f"Good news, order {spoken} hasn't shipped yet, so I can update the shipping address for you.",
                "shipped": f"Order {spoken} has already shipped with {carrier}, so we can't change the address, "
                           f"but you can ask {carrier} to redirect the package.",
                "delivered": f"Order {spoken} was already delivered on {info.get('eta')}, so the address can't be changed.",
                "cancelled": f"Order {spoken} was cancelled, so there's nothing to update.",
            }[status]
        else:
            text = {
                "processing": "Your order is still being prepared and hasn't shipped yet. "
                              "You'll get an email with tracking as soon as it ships.",
                "shipped": f"Your order shipped with {carrier} on {info.get('ship_date')} "
                           f"and should arrive on {info.get('eta')}.",
                "delivered": f"Your order was delivered on {info.get('eta')}.",
                "cancelled": "That order was cancelled, so it won't be shipped.",
            }[status]
        return AgentResult(text, "answer", calls)
