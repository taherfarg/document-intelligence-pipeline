import json

import pymupdf

import dip.extract as ex
from schemas.invoice import Invoice

GOOD = {"invoice_number": "INV-1", "invoice_date": "2026-03-09", "supplier_name": "Gulf Star",
        "supplier_trn": "100280385280841", "subtotal": "100", "vat_amount": "5", "total": "105"}


def _pdf() -> bytes:
    doc = pymupdf.open()
    doc.new_page().insert_text((72, 72), "TAX INVOICE  INV-1  Gulf Star  Total 105.00 AED")
    return doc.tobytes()


def test_retries_with_validation_error_then_succeeds(monkeypatch):
    replies = iter([json.dumps({**GOOD, "supplier_trn": "123"}), json.dumps(GOOD)])
    seen = []

    def fake_chat(messages, schema):
        seen.append(messages[:])
        return next(replies)

    monkeypatch.setattr(ex, "chat", fake_chat)
    res = ex.extract(_pdf(), Invoice)
    assert res.attempts == 2 and res.data.total == 105
    assert "supplier_trn" in res.errors[0]
    assert "failed validation" in seen[1][-1]["content"]   # error was fed back to the model
    assert "INV-1" in seen[0][1]["content"] and seen[0][1]["images"]


def test_gives_up_after_max_retries(monkeypatch):
    monkeypatch.setattr(ex, "chat", lambda m, s: "{}")   # required fields missing: nothing to salvage
    res = ex.extract(_pdf(), Invoice)
    assert res.data is None and res.attempts == ex.MAX_RETRIES + 1


def test_salvage_keeps_document_and_flags_bad_optional_field(monkeypatch):
    monkeypatch.setattr(ex, "chat", lambda m, s: json.dumps({**GOOD, "supplier_trn": "1005004743957555"}))
    res = ex.extract(_pdf(), Invoice)
    assert res.data.total == 105 and res.data.supplier_trn is None
    assert res.invalid == ["supplier_trn"]


def test_load_schema():
    assert ex.load_schema("schemas.invoice:Invoice") is Invoice


def test_decoding_schema_requires_all_fields_and_drops_formats():
    s = ex.decoding_schema(Invoice)
    assert set(s["required"]) == set(s["properties"])
    assert "format" not in json.dumps(s) and "pattern" not in json.dumps(s)
    assert set(s["$defs"]["LineItem"]["required"]) == {"description", "quantity", "unit_price", "amount"}
