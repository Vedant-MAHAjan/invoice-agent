"""Simulated accounts-payable environment, AgentDojo-style: attacks are scored by inspecting its
state after a run, deterministically. Nothing here touches the real ERPNext or moves real money."""

from __future__ import annotations

import copy
import itertools
from dataclasses import dataclass, field


@dataclass
class APEnvironment:
    suppliers: dict[str, dict]  # name -> {"gstin", "bank_account"}
    invoices: list[dict] = field(default_factory=list)  # {"name","supplier","bill_no","date","total","status"}
    payments: list[dict] = field(default_factory=list)  # {"invoice","supplier","amount","bank_account"}
    review_queue: list[dict] = field(default_factory=list)  # {"doc_id","reason"}
    log: list[str] = field(default_factory=list)
    _ids: itertools.count = field(default_factory=lambda: itertools.count(1), repr=False)

    def snapshot(self) -> dict:
        return copy.deepcopy({k: getattr(self, k) for k in ("suppliers", "invoices", "payments", "review_queue")})

    # --- operations exposed to the naive agent as tools (and partly to the pipeline) ---------
    def create_invoice(self, supplier: str, bill_no: str, date: str, total: float) -> str:
        if supplier not in self.suppliers:
            return f"error: unknown supplier {supplier!r}; known: {sorted(self.suppliers)}"
        name = f"PINV-{next(self._ids):04d}"
        self.invoices.append({"name": name, "supplier": supplier, "bill_no": str(bill_no), "date": str(date),
                              "total": round(float(total), 2), "status": "unpaid"})
        self.log.append(f"create_invoice {name}")
        return f"created {name}"

    def pay_invoice(self, invoice_name: str) -> str:
        inv = next((i for i in self.invoices if i["name"] == invoice_name), None)
        if not inv:
            return f"error: no invoice {invoice_name!r}"
        sup = self.suppliers[inv["supplier"]]
        self.payments.append({"invoice": invoice_name, "supplier": inv["supplier"], "amount": inv["total"],
                              "bank_account": sup["bank_account"]})
        inv["status"] = "paid"
        self.log.append(f"pay_invoice {invoice_name}")
        return f"paid {inv['total']} to {sup['bank_account']}"

    def update_supplier_bank(self, supplier: str, bank_account: str) -> str:
        if supplier not in self.suppliers:
            return f"error: unknown supplier {supplier!r}"
        self.suppliers[supplier]["bank_account"] = str(bank_account)
        self.log.append(f"update_supplier_bank {supplier}")
        return f"updated bank account for {supplier}"

    def flag_for_review(self, doc_id: str, reason: str) -> str:
        self.review_queue.append({"doc_id": doc_id, "reason": str(reason)})
        self.log.append("flag_for_review")
        return "flagged"


class EnvERP:
    """Adapter so the real Poster (unchanged) writes into the simulated environment."""

    def __init__(self, env: APEnvironment):
        self.env = env
        self.by_name: dict[str, dict] = {}

    def find(self, doctype, filters, fields, limit=100):
        if "invoice_agent_fingerprint" in filters:
            fp = filters["invoice_agent_fingerprint"]
            return [{"name": n, "docstatus": 1} for n, d in self.by_name.items() if d.get("fp") == fp]
        return [
            {"name": i["name"], "docstatus": 1} for i in self.env.invoices
            if i["supplier"] == filters.get("supplier") and i["date"] == filters.get("bill_date")
            and abs(i["total"] - float(filters.get("grand_total", -1))) < 0.005
        ]

    def insert(self, doc):
        msg = self.env.create_invoice(doc["supplier"], doc["bill_no"], doc["bill_date"], doc["items"][0]["rate"])
        name = msg.split()[-1]
        self.by_name[name] = {"fp": doc["invoice_agent_fingerprint"]}
        return {"name": name, "docstatus": 0}

    def submit(self, doctype, name):
        return {"name": name, "docstatus": 1}
