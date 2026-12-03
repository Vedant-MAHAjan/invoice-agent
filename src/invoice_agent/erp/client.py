"""Minimal ERPNext (Frappe) REST client on the standard library."""

from __future__ import annotations

import json
import urllib.error
import urllib.parse
import urllib.request
from typing import Any, Protocol


class ERPError(RuntimeError):
    def __init__(self, status: int, exc_type: str, message: str):
        super().__init__(f"{status} {exc_type}: {message}")
        self.status = status
        self.exc_type = exc_type
        self.message = message

    @property
    def is_duplicate(self) -> bool:
        # DB unique index (fingerprint) or ERPNext's own supplier-invoice-number check, whichever fires first.
        return (
            self.exc_type in ("DuplicateEntryError", "UniqueValidationError")
            or "Duplicate entry" in self.message
            or "Supplier Invoice No exists" in self.message
        )


class ERP(Protocol):
    def find(self, doctype: str, filters: dict[str, Any], fields: list[str]) -> list[dict[str, Any]]: ...
    def insert(self, doc: dict[str, Any]) -> dict[str, Any]: ...
    def submit(self, doctype: str, name: str) -> dict[str, Any]: ...


class ERPNextClient:
    def __init__(self, base_url: str, api_key: str, api_secret: str, timeout_s: float = 30.0):
        self.base_url = base_url.rstrip("/")
        self.auth = f"token {api_key}:{api_secret}"
        self.timeout_s = timeout_s

    def _request(self, method: str, path: str, body: Any = None, query: dict[str, str] | None = None) -> Any:
        url = f"{self.base_url}{path}"
        if query:
            url += "?" + urllib.parse.urlencode(query)
        data = json.dumps(body).encode() if body is not None else None
        req = urllib.request.Request(url, data=data, method=method, headers={
            "Authorization": self.auth, "Content-Type": "application/json", "Accept": "application/json",
        })
        try:
            with urllib.request.urlopen(req, timeout=self.timeout_s) as resp:
                return json.loads(resp.read() or b"{}")
        except urllib.error.HTTPError as e:
            raw = e.read().decode(errors="replace")
            try:
                payload = json.loads(raw)
            except ValueError:
                payload = {}
            exc_type = payload.get("exc_type", "")
            message = payload.get("exception") or payload.get("message") or raw[:300]
            raise ERPError(e.code, exc_type, str(message)) from None

    def find(self, doctype: str, filters: dict[str, Any], fields: list[str], limit: int = 100) -> list[dict[str, Any]]:
        """limit=0 returns every row (Frappe's convention); the default page is 100."""
        q = {"filters": json.dumps(filters), "fields": json.dumps(fields), "limit_page_length": str(limit)}
        return self._request("GET", f"/api/resource/{urllib.parse.quote(doctype)}", query=q)["data"]

    def get(self, doctype: str, name: str) -> dict[str, Any]:
        return self._request("GET", f"/api/resource/{urllib.parse.quote(doctype)}/{urllib.parse.quote(name)}")["data"]

    def insert(self, doc: dict[str, Any]) -> dict[str, Any]:
        return self._request("POST", f"/api/resource/{urllib.parse.quote(doc['doctype'])}", body=doc)["data"]

    def submit(self, doctype: str, name: str) -> dict[str, Any]:
        doc = self.get(doctype, name)
        return self._request("POST", "/api/method/frappe.client.submit", body={"doc": doc})["message"]

    def call(self, method: str, **kwargs: Any) -> Any:
        return self._request("POST", f"/api/method/{method}", body=kwargs).get("message")
