"""Example schema: Arabic/English tax invoice.

Any Pydantic model works as a schema. Optional `checks()` returns {field path: passed}
for cross-field rules (a path covers everything under it, e.g. "line_items.2"); failed fields get lower confidence instead of a hard error.
"""
import re
from datetime import date, datetime
from decimal import Decimal
from typing import Annotated

from pydantic import BaseModel, BeforeValidator, Field

from dip.arabic import fix_decimal_comma, to_ascii_digits


def _money(v):
    if isinstance(v, str):
        v = re.sub(r"[^\d.\-]", "", fix_decimal_comma(v))
    return v


def _date(v):
    if isinstance(v, str):
        v = to_ascii_digits(v).strip()
        for fmt in ("%Y-%m-%d", "%d/%m/%Y", "%d-%m-%Y", "%d.%m.%Y"):
            try:
                return datetime.strptime(v, fmt).date()
            except ValueError:
                pass
    return v


def _digits(v):
    return re.sub(r"\D", "", to_ascii_digits(v)) if isinstance(v, str) else v


Money = Annotated[Decimal, BeforeValidator(_money)]
Date = Annotated[date, BeforeValidator(_date)]


class LineItem(BaseModel):
    description: str
    quantity: Money
    unit_price: Money
    amount: Money


class Invoice(BaseModel):
    invoice_number: str
    invoice_date: Date
    supplier_name: str
    supplier_trn: Annotated[str | None, BeforeValidator(_digits)] = Field(None, pattern=r"^\d{15}$",
                                                                          description="UAE tax registration number, 15 digits")
    customer_name: str | None = None
    currency: str = Field("AED", description="ISO 4217 code")
    line_items: list[LineItem] = []
    subtotal: Money
    vat_amount: Money
    total: Money

    def checks(self) -> dict[str, bool]:
        cent = Decimal("0.01")
        rows = {f"line_items.{i}": abs(li.quantity * li.unit_price - li.amount) <= cent
                for i, li in enumerate(self.line_items)}   # per row, so one bad row doesn't flag all
        sub_ok = not self.line_items or abs(sum(li.amount for li in self.line_items) - self.subtotal) <= cent
        total_ok = abs(self.subtotal + self.vat_amount - self.total) <= cent
        return {**rows, "subtotal": sub_ok and total_ok, "vat_amount": total_ok, "total": total_ok}
