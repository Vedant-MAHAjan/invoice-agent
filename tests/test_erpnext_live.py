"""Idempotency against the real local ERPNext. Skipped unless ERPNEXT_LIVE=1 and the site is bootstrapped.

    ERPNEXT_LIVE=1 .venv/bin/pytest -q tests/test_erpnext_live.py
"""

import datetime as dt
import json
import os
import random
import uuid
from decimal import Decimal
from pathlib import Path

import pytest

from invoice_agent.erp.client import ERPError
from invoice_agent.erp.outbox import Outbox
from invoice_agent.erp.poster import DOCTYPE, FINGERPRINT_FIELD, Poster, PostingConfig, fingerprint
from invoice_agent.schema import Invoice

pytestmark = pytest.mark.skipif(os.environ.get("ERPNEXT_LIVE") != "1", reason="needs local ERPNext")

SUPPLIERS = Path("runs/erp/suppliers-midd.json")


class InjectedFault(RuntimeError):
    pass


class FaultyClient:
    """Wraps the real client; a queued fault fires just before or just after the real call."""

    def __init__(self, inner):
        self.inner = inner
        self.faults: list[str] = []

    def _maybe(self, point):
        if self.faults and self.faults[0] == point:
            self.faults.pop(0)
            raise InjectedFault(point)

    def find(self, *a):
        self._maybe("find")
        return self.inner.find(*a)

    def insert(self, doc):
        self._maybe("insert_before")
        out = self.inner.insert(doc)
        self._maybe("insert_after")
        return out

    def submit(self, *a):
        self._maybe("submit_before")
        out = self.inner.submit(*a)
        self._maybe("submit_after")
        return out


@pytest.fixture(scope="module")
def env():
    from invoice_agent.erp.setup import ABBR, COMPANY, ITEM_CODE, client_from_env

    mapping = json.loads(SUPPLIERS.read_text())
    supplier_id = next(k for k, v in mapping.items() if v == "Aviva Doors")
    config = PostingConfig(company=COMPANY, item_code=ITEM_CODE, default_currency="INR", supplier_names=mapping)
    return client_from_env(), config, supplier_id, ABBR


def invoice(number, total=None):
    # Unique amounts: the database persists across runs, and the same-bill duplicate check would
    # (correctly) send a repeat of supplier + date + amount to review.
    total = total or f"{random.randint(100_000, 9_999_999)}.{random.randint(10, 99)}"
    return Invoice(vendor_name="AVIVA DOORS", invoice_number=number, invoice_date=dt.date(2019, 4, 12),
                   total=Decimal(total))


def live_count(client, fp):
    return len([d for d in client.find(DOCTYPE, {FINGERPRINT_FIELD: fp}, ["name", "docstatus"]) if d["docstatus"] != 2])


def test_post_submits_with_correct_accounting(env, tmp_path):
    client, config, sid, _ = env
    number = f"LIVE-{uuid.uuid4().hex[:8]}"
    inv = invoice(number)
    r = Poster(client, Outbox(tmp_path / "o.sqlite"), config).post("live-1", inv, sid)
    doc = client.get(DOCTYPE, r.erp_name)
    assert doc["docstatus"] == 1 and doc["supplier"] == "Aviva Doors" and doc["bill_no"] == number
    assert Decimal(str(doc["grand_total"])) == inv.total and doc["currency"] == "INR"


def test_erpnext_rejects_same_supplier_invoice_number(env, tmp_path):
    client, config, sid, _ = env
    number = f"LIVE-{uuid.uuid4().hex[:8]}"
    p = Poster(client, Outbox(tmp_path / "o.sqlite"), config)
    inv = invoice(number)
    p.post("live-2", inv, sid)
    doc = p.build(inv, sid, "some-other-fingerprint-" + uuid.uuid4().hex[:6])
    with pytest.raises(ERPError) as e:
        client.insert(doc)  # bypass the poster: ERPNext's supplier-invoice-number check stops it
    assert e.value.is_duplicate and "Supplier Invoice No exists" in e.value.message


def test_database_unique_index_rejects_same_fingerprint(env, tmp_path):
    client, config, sid, _ = env
    number = f"LIVE-{uuid.uuid4().hex[:8]}"
    p = Poster(client, Outbox(tmp_path / "o.sqlite"), config)
    inv = invoice(number)
    p.post("live-2b", inv, sid)
    doc = p.build(inv.model_copy(update={"invoice_number": number + "-X"}), sid, fingerprint(sid, number))  # new bill_no, same fingerprint
    with pytest.raises(ERPError) as e:
        client.insert(doc)  # only the unique index can stop this one
    assert e.value.is_duplicate


@pytest.mark.parametrize("fault", ["insert_after", "submit_before", "submit_after"])
def test_fault_then_retry_is_exactly_once(env, tmp_path, fault):
    client, config, sid, _ = env
    number = f"LIVE-{uuid.uuid4().hex[:8]}"
    faulty = FaultyClient(client)
    faulty.faults = [fault]
    outbox = Outbox(tmp_path / "o.sqlite")
    inv = invoice(number)
    with pytest.raises(InjectedFault):
        Poster(faulty, outbox, config).post("live-3", inv, sid)
    r = Poster(faulty, outbox, config).post("live-3", inv, sid)  # restarted process
    assert r.state == "submitted" and r.adopted
    assert live_count(client, r.fingerprint) == 1


def test_chaos_live(env, tmp_path):
    """60 postings over 20 invoices with random faults: each ends up submitted exactly once."""
    client, config, sid, _ = env
    rng = random.Random(11)
    run = uuid.uuid4().hex[:6]
    invoices = {f"c{i}": invoice(f"CHAOS-{run}-{i:02d}") for i in range(20)}
    outbox = Outbox(tmp_path / "o.sqlite")
    faulty = FaultyClient(client)
    points = ["find", "insert_before", "insert_after", "submit_before", "submit_after"]
    for _ in range(60):
        doc_id = rng.choice(list(invoices))
        faulty.faults = [rng.choice(points)] if rng.random() < 0.5 else []
        try:
            Poster(faulty, outbox, config).post(doc_id, invoices[doc_id], sid)
        except InjectedFault:
            pass
    faulty.faults = []
    for doc_id, inv in invoices.items():
        Poster(faulty, outbox, config).post(doc_id, inv, sid)
    for doc_id, inv in invoices.items():
        assert live_count(client, fingerprint(sid, inv.invoice_number)) == 1
    assert outbox.counts() == {"submitted": 20}


def test_renumbered_resend_caught_by_same_bill_check(env, tmp_path):
    client, config, sid, _ = env
    number = f"LIVE-{uuid.uuid4().hex[:8]}"
    total = f"{random.randint(10_000, 99_999)}.25"  # unique amount so earlier runs can't collide
    outbox = Outbox(tmp_path / "o.sqlite")
    Poster(client, outbox, config).post("live-dup-1", invoice(number, total), sid)
    r = Poster(client, outbox, config).post("live-dup-2", invoice("RX-" + number, total), sid)
    assert r.state == "review"
    assert len(client.find(DOCTYPE, {"bill_no": "RX-" + number}, ["name"])) == 0
