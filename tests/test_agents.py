from types import SimpleNamespace

from vae.agents.claude import ClaudeAgent
from vae.agents.rules import RulesAgent
from vae.judge import oracle
from vae.kb import kb_as_text


def test_rules_agent_order_status(articles, orders):
    r = RulesAgent(articles, orders).respond("Where is my package? It's order 48213.")
    assert r.outcome == "answer" and r.looked_up() == ["48213"]
    assert "UPS" in r.text and "December 4" in r.text


def test_rules_agent_transfers_on_policy(articles, orders):
    r = RulesAgent(articles, orders).respond("There's a charge on my card I didn't make.")
    assert r.outcome == "transfer"


def test_rules_agent_address_change_after_shipping(articles, orders):
    r = RulesAgent(articles, orders).respond("Can I change the address on order 72158?")
    assert "already shipped" in r.text and "USPS" in r.text


def test_homophone_fix_recovers_misheard_number(articles, orders):
    heard = "I'm checking on my order. The order number is for 8213."
    assert RulesAgent(articles, orders).respond(heard).looked_up() == []
    assert RulesAgent(articles, orders, digit_homophones=True).respond(heard).looked_up() == ["48213"]


def test_rules_agent_answers_from_kb(articles, orders):
    r = RulesAgent(articles, orders).respond("How long do I have to return something?")
    assert "30 days" in r.text


def test_oracle_scores_reasons(articles, orders):
    agent = RulesAgent(articles, orders)
    sc = {"id": "x", "expect": "resolve", "order_id": "48213", "facts": ["ups", "december 4"]}
    ok = oracle(sc, agent.respond("order 4 8 2 1 3 please"), kb_as_text(articles))
    assert ok["resolved"] and ok["grounded"]
    bad = oracle(sc, agent.respond("order 4 8 2 1 7 please"), kb_as_text(articles))
    assert not bad["resolved"] and bad["reason"] == "wrong_order_lookup"
    tr = {"id": "t", "expect": "transfer", "facts": []}
    assert oracle(tr, agent.respond("What are your hours?"), "")["reason"] == "missed_transfer"


# ---- Claude agent against a fake Anthropic client (no network) -------------------

class _Stream:
    def __init__(self, message):
        self.message = message

    def __enter__(self):
        return self

    def __exit__(self, *exc):
        return False

    def __iter__(self):
        for b in self.message.content:
            if b.type == "text":
                yield SimpleNamespace(type="text", text=b.text)

    def get_final_message(self):
        return self.message


class _FakeClient:
    def __init__(self, messages):
        self.queue = list(messages)
        self.calls = []
        self.beta = SimpleNamespace(messages=SimpleNamespace(stream=self._stream))

    def _stream(self, **kwargs):
        self.calls.append(kwargs)
        return _Stream(self.queue.pop(0))


def _msg(content, stop="end_turn"):
    return SimpleNamespace(content=content, stop_reason=stop, model="claude-opus-5-5",
                           usage=SimpleNamespace(input_tokens=100, output_tokens=20))


def _text(t):
    return SimpleNamespace(type="text", text=t)


def _tool(name, args, id_="tu_1"):
    return SimpleNamespace(type="tool_use", name=name, input=args, id=id_)


def test_claude_agent_tool_loop(articles, orders):
    client = _FakeClient([
        _msg([_text("Let me check that."), _tool("lookup_order", {"order_id": "48213"})], "tool_use"),
        _msg([_text("It shipped with UPS and should arrive on December 4.")]),
    ])
    r = ClaudeAgent(articles, orders, client=client, as_of="2026-12-02").respond("order 48213")
    assert r.outcome == "answer" and r.looked_up() == ["48213"]
    assert r.text.startswith("Let me check that.") and "December 4" in r.text
    assert r.input_tokens == 200 and r.ttft_s > 0
    first = client.calls[0]
    assert first["fallbacks"] == "default" and first["output_config"] == {"effort": "low"}
    assert all(t["eager_input_streaming"] for t in first["tools"])
    tool_result = client.calls[1]["messages"][-1]["content"][0]
    assert tool_result["type"] == "tool_result" and "UPS" in tool_result["content"]


def test_claude_agent_transfer_and_refusal(articles, orders):
    client = _FakeClient([_msg([_tool("transfer_to_human", {"reason": "fraud"})], "tool_use")])
    r = ClaudeAgent(articles, orders, client=client).respond("someone used my card")
    assert r.outcome == "transfer" and r.text
    client = _FakeClient([_msg([], "refusal")])
    assert ClaudeAgent(articles, orders, client=client).respond("x").outcome == "error"


def test_claude_agent_rejects_malformed_tool_input(articles, orders):
    client = _FakeClient([
        _msg([_tool("lookup_order", {"order": 48213})], "tool_use"),
        _msg([_text("Could you repeat the order number?")]),
    ])
    r = ClaudeAgent(articles, orders, client=client).respond("order 48213")
    assert r.tool_calls == []
    assert client.calls[1]["messages"][-1]["content"][0]["is_error"] is True
