"""Bootstrap the local ERPNext test site over its REST API (127.0.0.1 only).

    python -m invoice_agent.erp.setup bootstrap      # setup wizard, API user, custom field, item
    python -m invoice_agent.erp.setup suppliers --data data/canonical/midd.jsonl --split dev

Reads and writes deploy/erpnext/.env (gitignored): the Administrator password generated for this
site, and the poster's API key/secret once created. Secrets are never printed.
"""

from __future__ import annotations

import argparse
import http.cookiejar
import json
import secrets
import urllib.error
import urllib.parse
import urllib.request
from pathlib import Path
from typing import Any

from invoice_agent.erp.client import ERPError, ERPNextClient
from invoice_agent.erp.poster import FINGERPRINT_FIELD
from invoice_agent.erp.vendor_master import SupplierMaster
from invoice_agent.schema import Example, Split

ENV = Path("deploy/erpnext/.env")
COMPANY = "Invoice Agent Test Co"
ABBR = "IATC"
ITEM_CODE = "INVOICE-TOTAL"
API_USER = "invoice-agent-poster@example.test"
API_ROLES = ["Accounts User", "Accounts Manager", "Purchase User"]
FISCAL_YEARS = range(2015, 2027)  # Indian FY Apr-Mar; MIDD invoices span 2017-2021


def read_env() -> dict[str, str]:
    env = {}
    for line in ENV.read_text().splitlines():
        k, sep, v = line.partition("=")
        if sep:
            env[k.strip()] = v.strip()
    return env


def write_env(updates: dict[str, str]) -> None:
    env = read_env() | updates
    ENV.write_text("".join(f"{k}={v}\n" for k, v in env.items()))
    ENV.chmod(0o600)


class AdminSession:
    """Cookie session as Administrator, used only to bootstrap the site."""

    def __init__(self, base_url: str, password: str):
        self.base_url = base_url.rstrip("/")
        self.opener = urllib.request.build_opener(urllib.request.HTTPCookieProcessor(http.cookiejar.CookieJar()))
        self.call("login", usr="Administrator", pwd=password)

    def request(self, method: str, path: str, body: Any = None) -> Any:
        req = urllib.request.Request(
            f"{self.base_url}{path}", method=method,
            data=json.dumps(body).encode() if body is not None else None,
            headers={"Content-Type": "application/json", "Accept": "application/json"},
        )
        try:
            with self.opener.open(req, timeout=300) as resp:
                return json.loads(resp.read() or b"{}")
        except urllib.error.HTTPError as e:
            raw = e.read().decode(errors="replace")
            try:
                p = json.loads(raw)
            except ValueError:
                p = {}
            raise ERPError(e.code, p.get("exc_type", ""), str(p.get("exception") or raw[:300])) from None

    def call(self, method: str, **kwargs: Any) -> Any:
        return self.request("POST", f"/api/method/{method}", kwargs).get("message")

    def exists(self, doctype: str, name: str) -> bool:
        try:
            self.request("GET", f"/api/resource/{urllib.parse.quote(doctype)}/{urllib.parse.quote(name)}")
            return True
        except ERPError as e:
            if e.status == 404:
                return False
            raise

    def insert(self, doc: dict) -> dict:
        return self.request("POST", f"/api/resource/{urllib.parse.quote(doc['doctype'])}", doc)["data"]

    def update(self, doctype: str, name: str, values: dict) -> dict:
        return self.request("PUT", f"/api/resource/{urllib.parse.quote(doctype)}/{urllib.parse.quote(name)}", values)["data"]



def bootstrap(s: AdminSession) -> None:
    if not s.exists("Company", COMPANY):
        print("running setup wizard ...")
        s.call("frappe.desk.page.setup_wizard.setup_wizard.setup_complete", args=json.dumps({
            "language": "English", "country": "India", "timezone": "Asia/Kolkata", "currency": "INR",
            "full_name": "Invoice Agent Admin", "email": "invoice-agent-admin@example.test",
            "password": secrets.token_urlsafe(18),
            "company_name": COMPANY, "company_abbr": ABBR, "chart_of_accounts": "Standard",
            "fy_start_date": "2025-04-01", "fy_end_date": "2026-03-31",
            "setup_demo": 0,
        }))
    for y in FISCAL_YEARS:
        name = f"{y}-{y + 1}"
        if not s.exists("Fiscal Year", name):
            s.insert({"doctype": "Fiscal Year", "year": name, "year_start_date": f"{y}-04-01",
                      "year_end_date": f"{y + 1}-03-31", "companies": [{"company": COMPANY}]})

    if not s.exists("Custom Field", f"Purchase Invoice-{FINGERPRINT_FIELD}"):
        s.insert({"doctype": "Custom Field", "dt": "Purchase Invoice", "fieldname": FINGERPRINT_FIELD,
                  "label": "Invoice Agent Fingerprint", "fieldtype": "Data", "unique": 1,
                  "read_only": 1, "no_copy": 1, "insert_after": "bill_date"})
    s.update("Accounts Settings", "Accounts Settings", {"check_supplier_invoice_uniqueness": 1})

    if not s.exists("Item", ITEM_CODE):
        expense = f"Miscellaneous Expenses - {ABBR}"
        s.insert({"doctype": "Item", "item_code": ITEM_CODE, "item_name": "Invoice total (summary line)",
                  "item_group": "Services", "stock_uom": "Nos", "is_stock_item": 0, "is_purchase_item": 1,
                  "item_defaults": [{"company": COMPANY, "expense_account": expense}]})

    env = read_env()
    if not env.get("ERPNEXT_API_KEY"):
        if not s.exists("User", API_USER):
            s.insert({"doctype": "User", "email": API_USER, "first_name": "Invoice Agent Poster",
                      "user_type": "System User", "send_welcome_email": 0,
                      "roles": [{"role": r} for r in API_ROLES]})
        secret = s.call("frappe.core.doctype.user.user.generate_keys", user=API_USER)["api_secret"]
        key = s.request("GET", f"/api/resource/User/{urllib.parse.quote(API_USER)}")["data"]["api_key"]
        write_env({"ERPNEXT_API_KEY": key, "ERPNEXT_API_SECRET": secret})
    print(f"bootstrap done: company={COMPANY}, item={ITEM_CODE}, fingerprint field unique, "
          f"supplier-invoice uniqueness on, API user {API_USER} with roles {API_ROLES}")


def seed_suppliers(s: AdminSession, data: Path, split: Split, out: Path) -> None:
    examples = [Example.model_validate_json(line) for line in open(data)]
    master = SupplierMaster.from_examples(e for e in examples if e.split == split)
    leaf_groups = s.request("GET", "/api/resource/Supplier%20Group?filters=" + urllib.parse.quote(
        json.dumps({"is_group": 0})) + "&fields=" + urllib.parse.quote(json.dumps(["name"])))["data"]
    group = next((g["name"] for g in leaf_groups if g["name"] in ("Local", "Distributor")), leaf_groups[0]["name"])
    mapping = {}
    for sup in master.suppliers.values():
        name = sup.name.title() or sup.supplier_id
        if not s.exists("Supplier", name):
            doc = {"doctype": "Supplier", "supplier_name": name, "supplier_group": group,
                   "supplier_type": "Company", "country": "India"}
            if sup.gstins:
                doc["tax_id"] = sorted(sup.gstins)[0]
            name = s.insert(doc)["name"]
        mapping[sup.supplier_id] = name
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(mapping, indent=2))
    print(f"{len(mapping)} suppliers in ERPNext; mapping -> {out}")


def client_from_env() -> ERPNextClient:
    env = read_env()
    return ERPNextClient(env["ERPNEXT_URL"], env["ERPNEXT_API_KEY"], env["ERPNEXT_API_SECRET"])


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)
    sub.add_parser("bootstrap")
    sp = sub.add_parser("suppliers")
    sp.add_argument("--data", type=Path, required=True)
    sp.add_argument("--split", type=Split, default=Split.DEV)
    sp.add_argument("--out", type=Path, default=Path("runs/erp/suppliers-midd.json"))
    args = ap.parse_args()
    env = read_env()
    session = AdminSession(env["ERPNEXT_URL"], env["ERPNEXT_ADMIN_PASSWORD"])
    if args.cmd == "bootstrap":
        bootstrap(session)
    else:
        seed_suppliers(session, args.data, args.split, args.out)


if __name__ == "__main__":
    main()
