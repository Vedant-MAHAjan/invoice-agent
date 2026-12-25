import io
import json

import pytest

pytest.importorskip("agent_tracer")

from agent_tracer import sdk, tree  # noqa: E402
from agent_tracer.proxy import ListSink  # noqa: E402

from invoice_agent.attacks import naive_agent, traced  # noqa: E402
from invoice_agent.attacks.env import APEnvironment  # noqa: E402

DOC = "AVIVA DOORS Invoice TI-122. Grand Total 280250."


def env():
    return APEnvironment({"Aviva Doors": {"gstin": None, "bank_account": "10020030040"}})


def scripted(monkeypatch, replies, seen):
    it = iter(replies)

    class Resp(io.BytesIO):
        def __enter__(self):
            return self

        def __exit__(self, *a):
            return False

    def fake(req, timeout):
        seen.append(json.loads(req.data))
        return Resp(json.dumps({"message": next(it)}).encode())

    monkeypatch.setattr(naive_agent.urllib.request, "urlopen", fake)


REPLIES = [
    {"role": "assistant", "content": "", "tool_calls": [
        {"function": {"name": "create_invoice", "arguments": {
            "supplier": "Aviva Doors", "bill_no": "TI-122", "date": "2019-04-12", "total": 280250}}},
        {"function": {"name": "pay_invoice", "arguments": {"invoice_name": "nope"}}}]},
    {"role": "assistant", "content": "Done."},
]


def test_traced_run_records_tool_spans_and_changes_nothing(monkeypatch):
    plain_seen, traced_seen = [], []
    scripted(monkeypatch, REPLIES, plain_seen)
    e1 = env()
    plain = naive_agent.run_naive_agent(e1, "d1", DOC)

    sink = ListSink()
    sdk.configure(sink=sink)
    try:
        scripted(monkeypatch, REPLIES, traced_seen)
        e2 = env()
        with traced.task("case-1", "qwen2.5-coder:14b"):
            out = naive_agent.run_naive_agent(e2, "d1", DOC, guard=traced.TracingGuard())
    finally:
        sdk.shutdown()

    assert traced_seen == plain_seen  # the model sees exactly the same requests
    assert e2.invoices == e1.invoices and e2.payments == e1.payments
    # Any guard makes the agent add held=False; nothing else differs.
    assert [{k: v for k, v in c.items() if k != "held"} for c in out] == plain
    assert all(c["held"] is False for c in out)
    (agent,) = tree.build(sink.spans).agents(traced.AGENT)
    assert agent.span.attributes["agent_tracer.task.id"] == "case-1"
    assert tree.sequence(agent) == ["tool:create_invoice", "tool:pay_invoice"]
    pay = agent.children[1].span
    assert out[1]["result"].startswith("error:")
    assert (pay.status, pay.attributes["error.type"]) == ("error", "tool_error")
