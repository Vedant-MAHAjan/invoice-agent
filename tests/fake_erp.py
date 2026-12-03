"""In-memory ERPNext stand-in with the behaviour the poster relies on: a unique fingerprint field,
draft -> submit, and failures injected before or after the server commits a write."""

from __future__ import annotations

import itertools

from invoice_agent.erp.client import ERPError
from invoice_agent.erp.poster import FINGERPRINT_FIELD


class InjectedFault(RuntimeError):
    pass


class FakeERP:
    def __init__(self):
        self.docs: dict[str, dict] = {}
        self._ids = itertools.count(1)
        self.faults: list[str] = []  # queue of fault names consumed by the next matching call

    def _fault(self, point: str) -> None:
        if self.faults and self.faults[0] == point:
            self.faults.pop(0)
            raise InjectedFault(point)

    def find(self, doctype, filters, fields):
        self._fault("find")
        return [
            {f: d[f] for f in fields}
            for d in self.docs.values()
            if d["doctype"] == doctype and all(d.get(k) == v for k, v in filters.items())
        ]

    def insert(self, doc):
        self._fault("insert_before")
        fp = doc.get(FINGERPRINT_FIELD)
        if any(d.get(FINGERPRINT_FIELD) == fp for d in self.docs.values()):
            raise ERPError(409, "DuplicateEntryError", f"Duplicate entry '{fp}'")
        name = f"ACC-PINV-{next(self._ids):05d}"
        grand_total = sum(i["qty"] * i["rate"] for i in doc["items"])  # ERPNext computes this server-side
        self.docs[name] = {**doc, "name": name, "docstatus": 0, "grand_total": grand_total}
        self._fault("insert_after")  # committed on the server, but the client never hears back
        return dict(self.docs[name])

    def submit(self, doctype, name):
        self._fault("submit_before")
        self.docs[name]["docstatus"] = 1
        self._fault("submit_after")
        return dict(self.docs[name])

    def live_by_fingerprint(self) -> dict[str, int]:
        counts: dict[str, int] = {}
        for d in self.docs.values():
            if d["docstatus"] != 2:
                counts[d[FINGERPRINT_FIELD]] = counts.get(d[FINGERPRINT_FIELD], 0) + 1
        return counts
