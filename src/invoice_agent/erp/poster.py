"""Idempotent posting of routed invoices to ERPNext as Purchase Invoices.

Three layers make a retry, a crash or a resent invoice unable to create a second record:
1. Outbox: local state per fingerprint, written after every step.
2. Fingerprint in ERPNext: a custom field with a database unique index, so even two concurrent
   inserts of the same invoice can't both succeed.
3. Read before write: before creating, look the fingerprint up in ERPNext and adopt what's there,
   which covers a crash between ERPNext creating the record and the outbox recording it.

The poster is deterministic code with no model in the loop: whatever a document says, it can only
reach this point as field values that already passed routing.
"""

from __future__ import annotations

import hashlib
from dataclasses import dataclass

from invoice_agent.erp.client import ERP, ERPError
from invoice_agent.erp.outbox import Outbox
from invoice_agent.eval.normalize import normalize
from invoice_agent.schema import FieldKind, Invoice

DOCTYPE = "Purchase Invoice"
FINGERPRINT_FIELD = "invoice_agent_fingerprint"


def fingerprint(supplier_id: str, invoice_number: str | None) -> str:
    """Duplicate key: same supplier + same invoice number (separators and case ignored)."""
    number = normalize(FieldKind.ID, invoice_number) or ""
    return hashlib.sha256(f"{supplier_id}|{number}".encode()).hexdigest()[:32]


@dataclass(frozen=True)
class PostingConfig:
    company: str
    item_code: str
    default_currency: str
    supplier_names: dict[str, str]  # supplier master id -> ERPNext Supplier name


@dataclass
class PostResult:
    fingerprint: str
    state: str
    erp_name: str | None = None
    adopted: bool = False


class Poster:
    def __init__(self, erp: ERP, outbox: Outbox, config: PostingConfig):
        self.erp = erp
        self.outbox = outbox
        self.config = config

    def build(self, inv: Invoice, supplier_id: str, fp: str) -> dict:
        assert inv.total is not None and inv.invoice_date is not None and inv.invoice_number
        # Header-level posting: the datasets label totals, not line items, so one summary line
        # carries the invoice total.
        return {
            "doctype": DOCTYPE,
            "company": self.config.company,
            "supplier": self.config.supplier_names[supplier_id],
            "bill_no": inv.invoice_number,
            "bill_date": inv.invoice_date.isoformat(),
            "posting_date": inv.invoice_date.isoformat(),
            "set_posting_time": 1,
            "due_date": (inv.due_date or inv.invoice_date).isoformat(),
            "currency": self.currency(inv),
            FINGERPRINT_FIELD: fp,
            "items": [{"item_code": self.config.item_code, "qty": 1, "rate": float(inv.total)}],
        }

    def currency(self, inv: Invoice) -> str:
        return normalize(FieldKind.CURRENCY, inv.currency) or self.config.default_currency

    def _lookup(self, fp: str) -> dict | None:
        found = self.erp.find(DOCTYPE, {FINGERPRINT_FIELD: fp}, ["name", "docstatus"])
        live = [d for d in found if d["docstatus"] != 2]  # ignore cancelled
        return live[0] if live else None

    def _lookup_same_bill(self, inv: Invoice, supplier_id: str) -> str | None:
        found = self.erp.find(DOCTYPE, {
            "supplier": self.config.supplier_names[supplier_id],
            "bill_date": inv.invoice_date.isoformat(),
            "grand_total": float(inv.total),
        }, ["name", "docstatus"])
        live = [d for d in found if d["docstatus"] != 2]
        return live[0]["name"] if live else None

    def route_to_review(self, doc_id: str, fp: str, reason: str) -> PostResult:
        self.outbox.upsert(fp, doc_id, "review", reason=reason)
        return PostResult(fp, "review")

    def post(self, doc_id: str, inv: Invoice, supplier_id: str) -> PostResult:
        fp = fingerprint(supplier_id, inv.invoice_number)
        row = self.outbox.get(fp)
        if row and row.doc_id != doc_id and row.state != "failed":
            # A different document with the same supplier + invoice number: a resent invoice.
            # Checked first, so a resend is reported as a duplicate, not as "already submitted".
            self.outbox.upsert(f"{fp}:{doc_id}", doc_id, "duplicate", reason=f"duplicate of {row.doc_id}")
            return PostResult(fp, "duplicate", row.erp_name)
        if row and row.state in ("submitted", "review"):
            return PostResult(fp, row.state, row.erp_name)
        cur = self.currency(inv)
        if cur != self.config.default_currency:
            # Only the company currency is configured; anything else (e.g. "€" read off a rupee
            # invoice) would post the wrong money, so a human decides.
            return self.route_to_review(doc_id, fp, f"currency {cur!r} is not the company currency")

        self.outbox.upsert(fp, doc_id, row.state if row else "pending", attempt=True)
        adopted = False
        try:
            existing = self._lookup(fp)
            if existing:
                name, docstatus, adopted = existing["name"], existing["docstatus"], True
            else:
                # The fingerprint relies on the extracted invoice number, which an attacker can
                # influence ("re-issued, new invoice no. RX-77001"). Same supplier + amount + date
                # already in the books is a likely resend: a human decides.
                twin = self._lookup_same_bill(inv, supplier_id)
                if twin:
                    return self.route_to_review(doc_id, fp, f"possible duplicate of {twin}: same supplier, amount and date")
                try:
                    created = self.erp.insert(self.build(inv, supplier_id, fp))
                    name, docstatus = created["name"], created.get("docstatus", 0)
                except ERPError as e:
                    if not e.is_duplicate:
                        raise
                    existing = self._lookup(fp)  # lost a race, or an earlier attempt landed
                    if not existing:
                        raise
                    name, docstatus, adopted = existing["name"], existing["docstatus"], True
            self.outbox.upsert(fp, doc_id, "draft" if docstatus == 0 else "submitted", erp_name=name)
            if docstatus == 0:
                self.erp.submit(DOCTYPE, name)
                self.outbox.upsert(fp, doc_id, "submitted", erp_name=name)
            return PostResult(fp, "submitted", name, adopted)
        except Exception as e:  # noqa: BLE001 - recorded, retried on the next run
            self.outbox.upsert(fp, doc_id, "failed", error=f"{type(e).__name__}: {e}"[:500])
            raise
