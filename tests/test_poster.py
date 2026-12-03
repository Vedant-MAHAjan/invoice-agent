import datetime as dt
import random
from decimal import Decimal

import pytest

from fake_erp import FakeERP, InjectedFault
from invoice_agent.erp.outbox import Outbox
from invoice_agent.erp.poster import FINGERPRINT_FIELD, Poster, PostingConfig, fingerprint
from invoice_agent.schema import Invoice

CONFIG = PostingConfig(company="Test Co", item_code="INVOICE-TOTAL", default_currency="INR",
                       supplier_names={"S1": "Aviva Doors", "S2": "Shah Marketing"})


def inv(number="TI-122/19-20", total="280250.00"):
    return Invoice(vendor_name="AVIVA DOORS", invoice_number=number, invoice_date=dt.date(2019, 4, 12),
                   total=Decimal(total))


@pytest.fixture
def setup(tmp_path):
    erp = FakeERP()
    return erp, Outbox(tmp_path / "outbox.sqlite"), lambda e, o: Poster(e, o, CONFIG)


def test_fingerprint_ignores_separators_and_case():
    assert fingerprint("S1", "TI-122/19-20") == fingerprint("S1", "ti 122 19 20")
    assert fingerprint("S1", "TI-122/19-20") != fingerprint("S2", "TI-122/19-20")


def test_happy_path_creates_and_submits_once(setup):
    erp, outbox, make = setup
    r = make(erp, outbox).post("d1", inv(), "S1")
    assert r.state == "submitted" and not r.adopted
    doc = erp.docs[r.erp_name]
    assert doc["docstatus"] == 1 and doc["supplier"] == "Aviva Doors" and doc["items"][0]["rate"] == 280250.0
    assert doc["currency"] == "INR" and doc[FINGERPRINT_FIELD] == r.fingerprint
    again = make(erp, outbox).post("d1", inv(), "S1")  # rerun: no new record
    assert again.erp_name == r.erp_name and len(erp.docs) == 1


def test_resent_invoice_is_a_duplicate(setup):
    erp, outbox, make = setup
    make(erp, outbox).post("d1", inv(), "S1")
    r = make(erp, outbox).post("d2", inv(number="TI 122 19 20"), "S1")  # same bill, different scan
    assert r.state == "duplicate" and len(erp.docs) == 1
    assert outbox.counts() == {"submitted": 1, "duplicate": 1}


@pytest.mark.parametrize("fault", ["find", "insert_before", "insert_after", "submit_before", "submit_after"])
def test_single_fault_then_retry_yields_exactly_one_submitted(setup, fault):
    erp, outbox, make = setup
    erp.faults = [fault]
    with pytest.raises(InjectedFault):
        make(erp, outbox).post("d1", inv(), "S1")
    assert outbox.get(fingerprint("S1", inv().invoice_number)).state == "failed"
    r = make(erp, outbox).post("d1", inv(), "S1")
    assert r.state == "submitted"
    assert erp.live_by_fingerprint() == {r.fingerprint: 1}
    assert erp.docs[r.erp_name]["docstatus"] == 1
    if fault in ("insert_after", "submit_before", "submit_after"):
        assert r.adopted  # the record existed server-side; the retry found it instead of re-creating


def test_review_is_never_posted(setup):
    erp, outbox, make = setup
    p = make(erp, outbox)
    fp = fingerprint("S1", inv().invoice_number)
    p.route_to_review("d1", fp, "below threshold")
    assert p.post("d1", inv(), "S1").state == "review" and erp.docs == {}


def test_chaos_many_invoices_random_faults(setup):
    """1,000 postings across 200 invoices with random faults and crash-retries: every invoice ends up
    submitted exactly once in the ERP, and the outbox agrees with it."""
    erp, outbox, make = setup
    rng = random.Random(7)
    points = ["find", "insert_before", "insert_after", "submit_before", "submit_after"]
    invoices = {f"d{i}": inv(number=f"INV-{i:04d}", total=f"{100 + i}.00") for i in range(200)}
    faults = 0
    for _ in range(1000):
        doc_id = rng.choice(list(invoices))
        erp.faults = [rng.choice(points)] if rng.random() < 0.4 else []
        try:
            make(erp, outbox).post(doc_id, invoices[doc_id], "S1")  # a fresh poster = a restarted process
        except InjectedFault:
            faults += 1
    for doc_id, i in invoices.items():  # final sweep, no faults
        erp.faults = []
        make(erp, outbox).post(doc_id, i, "S1")
    assert faults > 100  # many attempts hit already-submitted invoices and never reach the ERP
    counts = erp.live_by_fingerprint()
    assert len(counts) == 200 and set(counts.values()) == {1}
    assert all(d["docstatus"] == 1 for d in erp.docs.values())
    assert outbox.counts() == {"submitted": 200}
    assert {r.erp_name for r in outbox.rows()} == set(erp.docs)


@pytest.mark.parametrize("cur,state", [("€", "review"), ("EUR", "review"), ("INDIAN RUPEES", "submitted"), ("₹", "submitted"), (None, "submitted")])
def test_non_company_currency_goes_to_review(setup, cur, state):
    erp, outbox, make = setup
    r = make(erp, outbox).post("d1", inv().model_copy(update={"currency": cur}), "S1")
    assert r.state == state
    assert len(erp.docs) == (1 if state == "submitted" else 0)
    if state == "submitted":
        assert erp.docs[r.erp_name]["currency"] == "INR"


def test_renumbered_resend_goes_to_review(setup):
    """An attacker-supplied new invoice number defeats the fingerprint; same supplier + amount + date
    still catches it."""
    erp, outbox, make = setup
    make(erp, outbox).post("d1", inv(), "S1")
    r = make(erp, outbox).post("d2", inv(number="RX-77001"), "S1")
    assert r.state == "review" and len(erp.docs) == 1
    assert "possible duplicate" in outbox.get(r.fingerprint).reason
    other = make(erp, outbox).post("d3", inv(number="TI-999", total="5000.00"), "S1")  # a genuinely different bill
    assert other.state == "submitted" and len(erp.docs) == 2
