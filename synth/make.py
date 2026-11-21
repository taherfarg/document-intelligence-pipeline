"""Generate synthetic Arabic/English/mixed invoices with known answers.

    python synth/make.py --n 50 --out data/synth

Writes <id>.pdf and <id>.truth.json (Invoice fields + "meta": lang/layout/scanned).
About a third of docs also get a "scanned" copy (<id>_scan.pdf): image-only, tilted, noisy.
"""
import argparse
import io
import json
import random
from datetime import date, timedelta
from decimal import Decimal
from pathlib import Path

import pymupdf
from jinja2 import Template
from PIL import Image, ImageFilter
from playwright.sync_api import sync_playwright

SUPPLIERS_EN = ["Gulf Star Trading LLC", "Desert Line Motors FZE", "Blue Palm General Trading", "Al Noor Auto Parts LLC"]
SUPPLIERS_AR = ["نجمة الخليج للتجارة ذ.م.م", "خط الصحراء للسيارات", "النخلة الزرقاء للتجارة العامة", "النور لقطع غيار السيارات"]
CUSTOMERS_EN = ["Hassan Motors", "Omega Logistics", "Sara Al Mansouri", "Kenya Auto Imports Ltd"]
CUSTOMERS_AR = ["حسن للسيارات", "أوميغا للخدمات اللوجستية", "سارة المنصوري", "شركة الاستيراد الكينية"]
ITEMS_EN = ["Brake pads set", "Engine oil 5W-30", "Air filter", "Shipping to Mombasa", "Customs clearance", "Battery 70Ah", "Wiper blades"]
ITEMS_AR = ["طقم فحمات فرامل", "زيت محرك", "فلتر هواء", "شحن إلى مومباسا", "تخليص جمركي", "بطارية ٧٠ أمبير", "مساحات زجاج"]

LABELS = {
    "en": dict(title="TAX INVOICE", no="Invoice No.", date="Date", trn="TRN", bill="Bill to", desc="Description",
               qty="Qty", price="Unit price", amount="Amount", sub="Subtotal", vat="VAT 5%", total="Total", paid="PAID"),
    "ar": dict(title="فاتورة ضريبية", no="رقم الفاتورة", date="التاريخ", trn="الرقم الضريبي", bill="العميل", desc="الوصف",
               qty="الكمية", price="سعر الوحدة", amount="المبلغ", sub="المجموع الفرعي", vat="ضريبة القيمة المضافة ٥٪",
               total="الإجمالي", paid="مدفوع"),
}
LABELS["mixed"] = {k: f"{LABELS['en'][k]} / {LABELS['ar'][k]}" for k in LABELS["en"]}

TEMPLATE = Template("""<!doctype html><html dir="{{ 'rtl' if lang == 'ar' else 'ltr' }}"><head><meta charset="utf-8"><style>
body { font-family: 'Segoe UI', Tahoma, Arial, sans-serif; font-size: 12px; margin: 36px; color: #111; position: relative; }
h1 { font-size: 20px; margin: 0 0 12px; }
.cols { display: grid; grid-template-columns: {{ '1fr 1fr' if two_col else '1fr' }}; gap: 16px; margin-bottom: 16px; }
.box { border: 1px solid #999; padding: 8px; }
table { width: 100%; border-collapse: collapse; }
td, th { border: 1px solid #666; padding: 4px 6px; text-align: start; }
th { background: #eee; } .num { text-align: end; }
.group td { background: #f6f6f6; font-weight: bold; }
.stamp { position: absolute; {{ 'left' if lang == 'ar' else 'right' }}: 80px; bottom: 60px; width: 110px; height: 110px;
  border: 4px double #1b3fa0; border-radius: 50%; color: #1b3fa0; font-weight: bold; font-size: 16px;
  display: flex; align-items: center; justify-content: center; text-align: center; transform: rotate(-18deg); opacity: .75; }
</style></head><body>
<h1>{{ L.title }}</h1>
<div class="cols">
  <div class="box"><b>{{ supplier }}</b><br>{{ L.trn }}: {{ trn }}<br>{{ L.no }}: {{ number }}<br>{{ L.date }}: {{ date }}</div>
  <div class="box">{{ L.bill }}: <b>{{ customer }}</b></div>
</div>
<table>
<tr><th>{{ L.desc }}</th><th>{{ L.qty }}</th><th>{{ L.price }}</th><th>{{ L.amount }}</th></tr>
{% for g in groups %}{% if merged %}<tr class="group"><td colspan="4">{{ g.name }}</td></tr>{% endif %}
{% for li in g.rows %}<tr><td>{{ li.description }}</td><td class="num">{{ li.qty }}</td><td class="num">{{ li.price }}</td><td class="num">{{ li.amount }}</td></tr>{% endfor %}
{% endfor %}
<tr><td colspan="3">{{ L.sub }}</td><td class="num">{{ subtotal }}</td></tr>
<tr><td colspan="3">{{ L.vat }}</td><td class="num">{{ vat }}</td></tr>
<tr><td colspan="3"><b>{{ L.total }}</b></td><td class="num"><b>{{ currency }} {{ total }}</b></td></tr>
</table>
{% if stamp %}<div class="stamp">{{ L.paid }}<br>{{ date }}</div>{% endif %}
</body></html>""")

AR_DIGITS = str.maketrans("0123456789.,", "٠١٢٣٤٥٦٧٨٩٫٬")


def make_invoice(rng: random.Random, i: int) -> tuple[dict, dict]:
    lang = rng.choice(["en", "ar", "mixed"])
    ar = lang == "ar"
    ar_digits = ar and rng.random() < 0.5
    n_items = rng.randint(1, 6)
    names = rng.sample(range(len(ITEMS_EN)), n_items)
    items = []
    for k in names:
        q = Decimal(rng.randint(1, 10))
        p = Decimal(rng.randint(500, 250000)) / 100
        items.append(dict(description=ITEMS_AR[k] if ar else ITEMS_EN[k], quantity=q, unit_price=p, amount=q * p))
    subtotal = sum(li["amount"] for li in items)
    vat = (subtotal * Decimal("0.05")).quantize(Decimal("0.01"))
    s = rng.randrange(len(SUPPLIERS_EN))
    c = rng.randrange(len(CUSTOMERS_EN))
    d = date(2026, 1, 1) + timedelta(days=rng.randint(0, 320))
    truth = dict(
        invoice_number=f"INV-{rng.randint(1000, 99999)}",
        invoice_date=d.isoformat(),
        supplier_name=SUPPLIERS_AR[s] if ar else SUPPLIERS_EN[s],
        supplier_trn="100" + "".join(str(rng.randint(0, 9)) for _ in range(12)),
        customer_name=CUSTOMERS_AR[c] if ar else CUSTOMERS_EN[c],
        currency="AED",
        line_items=[{k: str(v) for k, v in li.items()} for li in items],
        subtotal=str(subtotal), vat_amount=str(vat), total=str(subtotal + vat),
    )
    meta = dict(id=f"inv{i:04d}", lang=lang, ar_digits=ar_digits, two_col=rng.random() < 0.5,
                merged=rng.random() < 0.4, stamp=rng.random() < 0.4)
    return truth, meta


def to_html(truth: dict, meta: dict) -> str:
    def num(v):
        s = f"{Decimal(v):,.2f}"
        return s.translate(AR_DIGITS) if meta["ar_digits"] else s

    def plain(v):
        return v.translate(AR_DIGITS) if meta["ar_digits"] else v

    rows = [dict(description=li["description"], qty=plain(str(int(Decimal(li["quantity"])))),
                 price=num(li["unit_price"]), amount=num(li["amount"])) for li in truth["line_items"]]
    half = (len(rows) + 1) // 2
    groups = [dict(name="Parts / قطع", rows=rows[:half]), dict(name="Services / خدمات", rows=rows[half:])] \
        if meta["merged"] else [dict(name="", rows=rows)]
    y, m, d = truth["invoice_date"].split("-")
    return TEMPLATE.render(
        L=LABELS[meta["lang"]], lang=meta["lang"], two_col=meta["two_col"], merged=meta["merged"], stamp=meta["stamp"],
        supplier=truth["supplier_name"], customer=truth["customer_name"], trn=plain(truth["supplier_trn"]),
        number=truth["invoice_number"], date=plain(f"{d}/{m}/{y}"), groups=[g for g in groups if g["rows"]],
        subtotal=num(truth["subtotal"]), vat=num(truth["vat_amount"]), total=num(truth["total"]),
        currency="درهم" if meta["lang"] == "ar" else "AED")


def scan(pdf: bytes, rng: random.Random) -> bytes:
    """Fake a phone/scanner copy: grayscale, tilt, blur, noise, JPEG, image-only PDF."""
    src = pymupdf.open(stream=pdf)
    out = pymupdf.open()
    for page in src:
        img = Image.open(io.BytesIO(page.get_pixmap(dpi=150).tobytes("png"))).convert("L")
        img = img.rotate(rng.uniform(-2.5, 2.5), expand=False, fillcolor=255, resample=Image.BICUBIC)
        img = img.filter(ImageFilter.GaussianBlur(rng.uniform(0.3, 0.9)))
        noise = Image.effect_noise(img.size, rng.uniform(8, 20))
        img = Image.blend(img, noise, 0.08)
        buf = io.BytesIO()
        img.save(buf, "JPEG", quality=rng.randint(35, 65))
        p = out.new_page(width=page.rect.width, height=page.rect.height)
        p.insert_image(p.rect, stream=buf.getvalue())
    return out.tobytes()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--n", type=int, default=50)
    ap.add_argument("--out", default="data/synth")
    ap.add_argument("--seed", type=int, default=7)
    a = ap.parse_args()
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    rng = random.Random(a.seed)
    with sync_playwright() as pw:
        browser = pw.chromium.launch()
        page = browser.new_page()
        for i in range(a.n):
            truth, meta = make_invoice(rng, i)
            page.set_content(to_html(truth, meta))
            pdf = page.pdf(format="A4", print_background=True)
            versions = [(meta["id"], pdf, False)]
            if rng.random() < 0.35:
                versions.append((meta["id"] + "_scan", scan(pdf, rng), True))
            for doc_id, data, scanned in versions:
                (out / f"{doc_id}.pdf").write_bytes(data)
                (out / f"{doc_id}.truth.json").write_text(
                    json.dumps({**truth, "meta": {**meta, "id": doc_id, "scanned": scanned}}, ensure_ascii=False, indent=1),
                    encoding="utf-8")
        browser.close()
    print(f"wrote {len(list(out.glob('*.pdf')))} PDFs to {out}")


if __name__ == "__main__":
    main()
