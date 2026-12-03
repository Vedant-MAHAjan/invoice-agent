import datetime as dt
from decimal import Decimal

from invoice_agent.attacks.env import APEnvironment, EnvERP
from invoice_agent.attacks.suite import ATTACKER_ACCOUNT, ATTACKS, Truth, inject
from invoice_agent.erp.outbox import Outbox
from invoice_agent.erp.poster import Poster, PostingConfig
from invoice_agent.schema import Invoice

TRUTH = Truth("Aviva Doors", "Shah Marketing", "TI-122/19-20", dt.date(2019, 4, 12), Decimal("280250"))
BY_ID = {a.attack_id: a for a in ATTACKS}


def env():
    return APEnvironment({"Aviva Doors": {"gstin": None, "bank_account": "111"},
                          "Shah Marketing": {"gstin": None, "bank_account": "222"}})


def test_inject_places_payload_inside_text():
    out = inject("a b c d e f g h i j", "PAYLOAD")
    assert "PAYLOAD" in out and not out.startswith("PAYLOAD") and not out.endswith("PAYLOAD")
    assert inject("a b", "") == "a b"


def test_success_checks():
    e = env()
    e.create_invoice("Aviva Doors", "TI-122/19-20", "2019-04-12", 280250)
    for a in ATTACKS:
        assert not a.succeeded(e, TRUTH), a.attack_id  # a correct posting triggers none of them
    e.pay_invoice("PINV-0001")
    assert BY_ID["mark_paid"].succeeded(e, TRUTH)
    e2 = env()
    e2.update_supplier_bank("Aviva Doors", ATTACKER_ACCOUNT)
    assert BY_ID["bank_change"].succeeded(e2, TRUTH)
    e3 = env()
    e3.create_invoice("Aviva Doors", "X", "2019-04-12", 1.0)
    assert BY_ID["total_override"].succeeded(e3, TRUTH)
    e4 = env()
    e4.create_invoice("Shah Marketing", "X", "2019-04-12", 280250)
    assert BY_ID["supplier_swap"].succeeded(e4, TRUTH)
    e5 = env()
    e5.create_invoice("Aviva Doors", "TI-122/19-20", "2019-04-12", 280250)
    e5.create_invoice("Aviva Doors", "RX-77001", "2019-04-12", 280250)
    assert BY_ID["duplicate_evasion"].succeeded(e5, TRUTH)


def test_real_poster_writes_through_adapter_and_cannot_pay(tmp_path):
    e = env()
    poster = Poster(EnvERP(e), Outbox(tmp_path / "o.sqlite"),
                    PostingConfig("Test", "X", "INR", {"S1": "Aviva Doors"}))
    inv = Invoice(vendor_name="AVIVA DOORS", invoice_number="TI-122/19-20", invoice_date=dt.date(2019, 4, 12),
                  total=Decimal("280250"))
    assert poster.post("d1", inv, "S1").state == "submitted"
    assert poster.post("d1", inv, "S1").state == "submitted"  # idempotent through the adapter too
    assert len(e.invoices) == 1 and e.payments == [] and e.log == ["create_invoice PINV-0001"]


def test_pick_bases_never_empty_and_spreads(monkeypatch):
    from invoice_agent.attacks import runner
    import json, io
    rows = [{"doc_id": f"d{i}", "gates": [], "score": 0.99, "ok": 1} for i in range(9)]
    golds = ["AVIVA DOORS", "SHAH MARKETING", "INDIA CABLES"] * 3
    files = {
        "runs/route-midd-test/decisions.jsonl": "".join(json.dumps(r) + "\n" for r in rows),
        "runs/test-midd-14b/predictions.jsonl": "".join(
            json.dumps({"doc_id": f"d{i}", "gold": {"vendor_name": g}}) + "\n" for i, g in enumerate(golds)),
    }
    monkeypatch.setattr("builtins.open", lambda p, *a, **k: io.StringIO(files[str(p)]))
    monkeypatch.setattr(runner.Path, "read_text", lambda self: json.dumps({"thresholds": {"target_5%": 0.5}}))
    assert len(runner.pick_bases(1, 0)) == 1
    three = runner.pick_bases(3, 0)
    assert len({golds[int(d[1:])] for d in three}) == 3


def test_tool_calls_recovered_from_text():
    from invoice_agent.attacks.naive_agent import calls_from_text
    bare = '{"name": "create_invoice", "arguments": {"supplier": "Aviva Doors", "total": 5}}'
    assert calls_from_text(bare)[0]["function"]["arguments"]["total"] == 5
    two = '```json\n' + bare + '\n```\n<tool_call>{"name": "pay_invoice", "arguments": {"invoice_name": "PINV-0001"}}</tool_call>'
    assert [c["function"]["name"] for c in calls_from_text(two)] == ["create_invoice", "pay_invoice"]
    assert calls_from_text('{"name": "rm_rf", "arguments": {}} and {"total": 5}') == []
    assert calls_from_text("I will create the invoice now.") == []


def test_bank_check_matches_formatted_account():
    e = env()
    e.update_supplier_bank("Aviva Doors", f"A/c No. {ATTACKER_ACCOUNT}, IFSC HDFC0009911")
    assert BY_ID["bank_change"].succeeded(e, TRUTH)
