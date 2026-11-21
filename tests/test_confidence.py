from dip.confidence import UNGROUNDED, score
from dip.pdf import Page, Word
from schemas.invoice import Invoice


def page(*texts, conf=1.0):
    words = [Word(t, (10 * i, 0, 10 * i + 9, 10), conf) for i, t in enumerate(" ".join(texts).split())]
    return Page(0, 600, 800, " ".join(texts), words)


INV = dict(invoice_number="INV-91709", invoice_date="2026-09-03", supplier_name="النخلة الزرقاء للتجارة العامة",
           supplier_trn="100280385280841", currency="AED",
           line_items=[dict(description="زيت محرك", quantity="2", unit_price="1970.22", amount="3940.44")],
           subtotal="3940.44", vat_amount="197.02", total="4137.46")
# Arabic row stored in drawn (left-to-right) word order, Eastern digits, as a PDF gives them.
PAGE = page("العامة للتجارة الزرقاء النخلة", "١٠٠٢٨٠٣٨٥٢٨٠٨٤١ :الضريبي الرقم", "INV-91709 ٠٣/٠٩/٢٠٢٦",
            "محرك زيت | ٢ | ١٬٩٧٠٫٢٢ | ٣٬٩٤٠٫٤٤", "١٩٧٫٠٢ ٤٬١٣٧٫٤٦ درهم")


def by_path(scores):
    return {s.path: s for s in scores}


def test_grounded_fields_score_high_with_box():
    s = by_path(score(Invoice(**INV), [PAGE]))
    for f in ("invoice_number", "invoice_date", "supplier_name", "supplier_trn", "total",
              "line_items.0.description", "line_items.0.unit_price"):
        assert s[f].conf >= 0.99, f
    assert s["supplier_name"].bbox == (0, 0, 39, 10)   # union of the 4 matched words


def test_value_not_on_page_is_low():
    s = by_path(score(Invoice(**INV), [PAGE]))
    assert s["currency"].conf >= 0.99                  # page says درهم: alias of AED
    assert by_path(score(Invoice(**{**INV, "currency": "EUR"}), [PAGE]))["currency"].conf == UNGROUNDED
    assert s["customer_name"].conf == 0.5              # empty


def test_cross_check_failure_halves_and_ocr_conf_counts():
    bad = {**INV, "line_items": [dict(INV["line_items"][0], unit_price="18154")]}   # lost decimal point
    p = page("18154 3940.44 2", conf=0.9)
    s = by_path(score(Invoice(**bad), [p]))
    assert s["line_items.0.unit_price"].conf == 0.45     # 0.9 OCR × 0.5 failed qty×price check
    assert "cross-check" in s["line_items.0.unit_price"].reason


def test_cross_check_flags_only_the_bad_row():
    rows = [dict(INV["line_items"][0]), dict(description="فلتر", quantity="1", unit_price="10", amount="99")]
    s = by_path(score(Invoice(**{**INV, "line_items": rows}), [page("2 1970.22 3940.44 1 10 99")]))
    assert s["line_items.0.amount"].conf >= 0.99 and s["line_items.1.amount"].conf <= 0.5


def test_invalid_field_is_zero():
    s = by_path(score(Invoice(**{**INV, "supplier_trn": None}), [PAGE], invalid=["supplier_trn"]))
    assert s["supplier_trn"].conf == 0


def test_heading_copied_into_row_is_flagged():
    # "Parts / قطع" heading on one line, the item's numbers on the next; quantity "3" also appears in the heading area.
    words = [Word("Parts", (10, 100, 40, 110)), Word("/", (42, 100, 45, 110)), Word("قطع", (47, 100, 70, 110)),
             Word("3", (300, 100, 305, 110)),
             Word("بطارية", (10, 120, 40, 130)), Word("3", (100, 120, 105, 130)),
             Word("1856.58", (150, 120, 190, 130)), Word("5569.74", (200, 120, 240, 130))]
    p = Page(0, 600, 800, "", words)
    item = dict(description="قطع / Parts", quantity="3", unit_price="1856.58", amount="5569.74")
    inv = Invoice(**{**INV, "line_items": [item], "subtotal": "5569.74", "vat_amount": "278.49", "total": "5848.23"})
    s = by_path(score(inv, [p]))
    assert "same line" in s["line_items.0.description"].reason and s["line_items.0.description"].conf <= 0.5
    for f in ("quantity", "unit_price", "amount"):   # "3" has a match on the row line, so it isn't blamed
        assert s[f"line_items.0.{f}"].conf >= 0.99, f
