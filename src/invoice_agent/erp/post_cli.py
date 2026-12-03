"""End to end: take routed extractions and post the auto-post ones to ERPNext; the rest go to review.

    invoice-post --predictions runs/test-midd-14b/predictions.jsonl \
        --decisions runs/route-midd-test/decisions.jsonl --model runs/frozen/route-midd.json \
        --target 5% --data data/canonical/midd.jsonl --master-split dev \
        --suppliers runs/erp/suppliers-midd.json --outbox runs/erp/outbox-midd-test.sqlite
"""

from __future__ import annotations

import argparse
import json
from collections import Counter
from pathlib import Path

from invoice_agent.erp.outbox import Outbox
from invoice_agent.erp.poster import Poster, PostingConfig, fingerprint
from invoice_agent.erp.vendor_master import SupplierMaster
from invoice_agent.route.signals import CRITICAL_FIELDS
from invoice_agent.schema import Example, Invoice, Split


def main(argv: list[str] | None = None) -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--predictions", type=Path, required=True)
    ap.add_argument("--decisions", type=Path, required=True)
    ap.add_argument("--model", type=Path, required=True, help="frozen routing model with thresholds")
    ap.add_argument("--target", default="5%")
    ap.add_argument("--data", type=Path, required=True)
    ap.add_argument("--master-split", type=Split, default=Split.DEV)
    ap.add_argument("--suppliers", type=Path, required=True)
    ap.add_argument("--outbox", type=Path, required=True)
    args = ap.parse_args(argv)

    from invoice_agent.erp.setup import COMPANY, ITEM_CODE, client_from_env

    threshold = json.loads(args.model.read_text())["thresholds"][f"target_{args.target}"]
    examples = {e.doc_id: e for e in (Example.model_validate_json(line) for line in open(args.data))}
    master = SupplierMaster.from_examples(e for e in examples.values() if e.split == args.master_split)
    decisions = {json.loads(line)["doc_id"]: json.loads(line) for line in open(args.decisions)}
    config = PostingConfig(company=COMPANY, item_code=ITEM_CODE, default_currency="INR",
                           supplier_names=json.loads(args.suppliers.read_text()))
    args.outbox.parent.mkdir(parents=True, exist_ok=True)
    poster = Poster(client_from_env(), Outbox(args.outbox), config)

    outcome: Counter = Counter()
    wrong_posted = []
    for line in open(args.predictions):
        r = json.loads(line)
        doc_id = r["doc_id"]
        inv = Invoice.model_validate(r["prediction"])
        d = decisions[doc_id]
        sid = master.resolve(inv.vendor_name, inv.vendor_tax_id).supplier_id
        auto = not d["gates"] and d["score"] >= threshold and sid is not None
        if not auto:
            reason = ",".join(d["gates"]) or f"score {d['score']:.3f} < {threshold:.3f}"
            poster.route_to_review(doc_id, fingerprint(sid or "unknown", inv.invoice_number) + f":{doc_id}", reason)
            outcome["review"] += 1
            continue
        try:
            res = poster.post(doc_id, inv, sid)
        except Exception as e:  # noqa: BLE001 - recorded in the outbox as failed; retried next run
            outcome["failed"] += 1
            print(f"   failed: {doc_id}: {e}"[:200])
            continue
        outcome[res.state] += 1
        if res.state == "submitted" and not d["ok"]:
            wrong_posted.append((doc_id, sorted(set(r["errors"]) & set(CRITICAL_FIELDS))))

    total = sum(outcome.values())
    posted = outcome["submitted"]
    print(f"{total} invoices: {dict(outcome)}")
    print(f"auto-posted to ERPNext: {posted} ({posted / total:.1%}); "
          f"wrong among posted: {len(wrong_posted)} ({len(wrong_posted) / max(posted, 1):.1%})")
    for doc_id, errs in wrong_posted[:10]:
        print(f"   wrong: {doc_id}  {errs}")


if __name__ == "__main__":
    main()
