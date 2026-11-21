import json

import pymupdf
import pytest
from fastapi.testclient import TestClient

import dip.api as api
import dip.extract as ex
from dip import store

GOOD = {"invoice_number": "INV-1", "invoice_date": "2026-03-09", "supplier_name": "Gulf Star",
        "supplier_trn": "100280385280841", "currency": "AED", "subtotal": "100", "vat_amount": "5", "total": "105"}


def _pdf(extra: str = "") -> bytes:
    doc = pymupdf.open()
    doc.new_page().insert_text((72, 72), "TAX INVOICE INV-1 09/03/2026 Gulf Star TRN 100280385280841 "
                                         "Subtotal 100.00 VAT 5.00 Total 105.00 AED\n" + extra)
    return doc.tobytes()


@pytest.fixture
def client(tmp_path, monkeypatch):
    monkeypatch.setattr(store, "DB", str(tmp_path / "t.db"))
    monkeypatch.setattr(ex, "chat", lambda m, s: json.dumps(GOOD))   # no model needed
    return TestClient(api.app)


def test_upload_scores_and_stores(client):
    r = client.post("/documents", files={"file": ("inv.pdf", _pdf(), "application/pdf")})
    assert r.status_code == 201, r.text
    doc = r.json()
    assert doc["data"]["total"] == "105"
    f = {x["path"]: x for x in doc["fields"]}
    assert f["invoice_number"]["status"] == "auto" and f["invoice_number"]["bbox"]
    assert f["customer_name"]["status"] == "review"           # empty → can't verify
    assert doc["needs_review"] == sum(x["status"] == "review" for x in doc["fields"])
    assert client.get(f"/documents/{doc['id']}").json() == doc
    assert client.get("/documents").json()[0]["needs_review"] == doc["needs_review"]


def test_rejects_non_pdf_and_foreign_schema(client):
    assert client.post("/documents", files={"file": ("x.pdf", b"hello", "application/pdf")}).status_code == 400
    for bad in ("os:system", "schemas.invoice:nope", "schemas.invoice:Decimal"):
        r = client.post("/documents", params={"schema": bad}, files={"file": ("i.pdf", _pdf(), "application/pdf")})
        assert r.status_code == 400, bad


def test_missing_document_404(client):
    assert client.get("/documents/999").status_code == 404


def _upload(client, extra: str = ""):
    return client.post("/documents", files={"file": ("inv.pdf", _pdf(extra), "application/pdf")}).json()


def test_fix_normalizes_logs_correction_and_feeds_next_prompt(client, monkeypatch):
    doc = _upload(client)
    f = {x["path"]: x for x in doc["fields"]}
    r = client.post(f"/fields/{f['subtotal']['id']}", json={"value": "١٠٠٫٥٠"})
    assert r.status_code == 200, r.text
    after = {x["path"]: x for x in r.json()["fields"]}
    assert after["subtotal"]["value"] == "100.50" and after["subtotal"]["status"] == "corrected"
    assert r.json()["data"]["subtotal"] == "100.50"

    db = store.connect()
    c = db.execute("select field, old, new, context from corrections").fetchone()
    assert (c["field"], c["old"], c["new"]) == ("subtotal", "100", "100.50")
    assert "Subtotal" in c["context"]                     # the page line that holds the value

    prompts = []
    monkeypatch.setattr(ex, "chat", lambda m, s: prompts.append(m[0]["content"]) or json.dumps(GOOD))
    _upload(client)
    assert "correct value '100.50'" in prompts[0]


def test_accept_keeps_value_and_bad_value_is_rejected(client):
    doc = _upload(client)
    f = {x["path"]: x for x in doc["fields"]}
    r = client.post(f"/fields/{f['customer_name']['id']}", json={"value": None})
    assert {x["path"]: x for x in r.json()["fields"]}["customer_name"]["status"] == "accepted"
    r = client.post(f"/fields/{f['supplier_trn']['id']}", json={"value": "123"})
    assert r.status_code == 422 and "supplier_trn" in r.json()["detail"]
    assert client.get(f"/documents/{doc['id']}").json()["data"]["supplier_trn"] == "100280385280841"   # unchanged
    assert store.connect().execute("select count(*) from corrections").fetchone()[0] == 0


def test_page_image(client):
    doc = _upload(client)
    r = client.get(f"/documents/{doc['id']}/pages/0.png")
    assert r.status_code == 200 and r.content.startswith(b"\x89PNG")
    assert client.get(f"/documents/{doc['id']}/pages/5.png").status_code == 404


def test_fixing_the_bad_value_clears_its_row(client, monkeypatch):
    bad_row = {**GOOD, "line_items": [{"description": "Battery", "quantity": "4", "unit_price": "18154", "amount": "726.16"}],
               "subtotal": "726.16", "vat_amount": "36.31", "total": "762.47"}
    monkeypatch.setattr(ex, "chat", lambda m, s: json.dumps(bad_row))
    doc = _upload(client, "Battery 4 18154 726.16")
    f = {x["path"]: x for x in doc["fields"]}
    assert f["line_items.0.amount"]["status"] == "review"
    after = client.post(f"/fields/{f['line_items.0.unit_price']['id']}", json={"value": "181.54"}).json()
    g = {x["path"]: x for x in after["fields"]}
    assert g["line_items.0.unit_price"]["status"] == "corrected"
    assert g["line_items.0.amount"]["status"] == "auto" and g["line_items.0.quantity"]["status"] == "auto"
