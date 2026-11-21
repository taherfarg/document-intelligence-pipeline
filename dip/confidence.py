"""Per-field confidence: is the extracted value actually on the page, and does it pass the schema's checks?

    conf = grounding × checks
    grounding = how well the value matches a run of page words × those words' OCR confidence
    checks    = 0.5 if a cross-field rule in schema.checks() fails for the field, else 1
    row       = 0.5 if a list item's field sits on a different line than the rest of its row
Fields dropped as invalid get 0; empty values get NULL_CONF (absence can't be verified).
ponytail: heuristic score calibrated on synthetic data; upgrade to token logprobs or a learned
calibrator if the review rate stays high on real documents.
"""
from collections import Counter
from dataclasses import dataclass
from datetime import date
from decimal import Decimal, InvalidOperation
from difflib import SequenceMatcher
from statistics import median

from pydantic import BaseModel

from dip.arabic import match_key
from dip.pdf import Page

THRESHOLD = 0.9    # fields at or above are auto-accepted; set from `eval.py --extract` calibration
NULL_CONF = 0.5
UNGROUNDED = 0.3   # value not found on the page (inferred, e.g. currency from "درهم", or hallucinated)
MIN_RATIO = 0.8    # fuzzy matches below this count as not found
ROW_TOL = 0.6      # × word height: how far a row's fields may sit from the row's line


@dataclass
class FieldScore:
    path: str              # "line_items.0.amount"
    value: str | None
    conf: float
    page: int | None = None
    bbox: tuple[float, float, float, float] | None = None
    reason: str = ""


def norm(s: str) -> str:
    return match_key(s).replace(",", "")


# Values the model normalizes, printed differently on the page.
# ponytail: one global table; move to a per-schema hook when a second schema needs its own.
ALIASES = {"AED": ["درهم", "د.إ", "Dhs", "dirham"], "SAR": ["ريال", "ر.س"], "USD": ["$", "دولار"]}


def renderings(value: str) -> list[str]:
    """Ways a value can be printed on the page."""
    if value in ALIASES:
        return [value, *ALIASES[value]]
    try:
        d = date.fromisoformat(value)
        return [d.strftime("%d/%m/%Y"), d.strftime("%d-%m-%Y"), value]
    except ValueError:
        pass
    try:
        n = Decimal(value)
        return [f"{n:.2f}", str(int(n))] if n == int(n) else [f"{n:.2f}", str(n)]
    except InvalidOperation:
        return [value]


def flatten(obj, prefix=""):
    if isinstance(obj, dict):
        for k, v in obj.items():
            yield from flatten(v, f"{prefix}{k}.")
    elif isinstance(obj, list):
        for i, v in enumerate(obj):
            yield from flatten(v, f"{prefix}{i}.")
    else:
        yield prefix[:-1], None if obj is None else str(obj)


def ground(value: str, pages: list[Page]):
    """(score, page, bbox, alternatives) of the best match among windows of page words, word order ignored.

    alternatives: every (page, bbox) that matches equally well. Short values ("3") often repeat.
    """
    best, alts = 0.0, []
    for r in renderings(value):
        target = sorted(norm(r).split())
        if not target:
            continue
        k, joined = len(target), " ".join(target)
        for page in pages:
            toks = [norm(w.text) for w in page.words]
            for size in {k, k + 1}:   # +1: OCR may split a token
                for i in range(len(toks) - size + 1):
                    cand = " ".join(sorted(" ".join(toks[i:i + size]).split()))
                    sm = SequenceMatcher(None, cand, joined)
                    if sm.real_quick_ratio() < MIN_RATIO or sm.quick_ratio() < MIN_RATIO:
                        continue
                    ratio = sm.ratio()
                    if ratio < MIN_RATIO:
                        continue
                    ws = page.words[i:i + size]
                    score = ratio * sum(w.conf for w in ws) / len(ws)
                    if score < best - 1e-6:
                        continue
                    bb = [w.bbox for w in ws]
                    loc = (page.number, (min(b[0] for b in bb), min(b[1] for b in bb),
                                         max(b[2] for b in bb), max(b[3] for b in bb)))
                    if score > best + 1e-6:
                        best, alts = score, [loc]
                    elif loc not in alts:
                        alts.append(loc)
    return (best, *alts[0], alts) if alts else (0.0, None, None, [])


def _row(path: str) -> str | None:
    """'line_items.2.amount' → 'line_items.2'; None outside lists."""
    parts = path.split(".")
    idx = [i for i, part in enumerate(parts[:-1]) if part.isdigit()]
    return ".".join(parts[:idx[-1] + 1]) if idx else None


def off_row(row_alts: dict[str, list]) -> set[str]:
    """Fields of one list item that are printed on a different line than the rest of the item.

    The row's line is the median of fields with a single match (prices, amounts); a field is off
    the row if none of its equally good matches lies on that line. Catches a heading copied into a
    row (description from "Parts / قطع", numbers from the line below).
    """
    yc = lambda b: (b[1] + b[3]) / 2  # noqa: E731
    unique = [alts[0] for alts in row_alts.values() if len(alts) == 1]
    if len(unique) < 2:
        return set()
    page = Counter(pg for pg, _ in unique).most_common(1)[0][0]
    on_page = [b for pg, b in unique if pg == page]
    y, tol = median(yc(b) for b in on_page), ROW_TOL * median(b[3] - b[1] for b in on_page)
    return {path for path, alts in row_alts.items()
            if alts and not any(pg == page and abs(yc(b) - y) <= tol for pg, b in alts)}


def score(data: BaseModel, pages: list[Page], invalid: list[str] = ()) -> list[FieldScore]:
    checks = data.checks() if hasattr(data, "checks") else {}
    failed = [k for k, ok in checks.items() if not ok]
    out, rows = [], {}
    for path, value in flatten(data.model_dump(mode="json")):
        top = path.split(".")[0]
        if top in invalid:
            out.append(FieldScore(path, None, 0.0, reason="never validated"))
            continue
        if value is None:
            out.append(FieldScore(path, None, NULL_CONF, reason="empty"))
            continue
        g, page, bbox, alts = ground(value, pages)
        if _row(path):
            rows.setdefault(_row(path), {})[path] = alts
        conf, reason = (g, "") if g else (UNGROUNDED, "not found on page")
        if any(path == f or path.startswith(f + ".") for f in failed):
            conf, reason = conf * 0.5, (reason + "; " if reason else "") + "cross-check failed"
        out.append(FieldScore(path, value, round(conf, 3), page, bbox, reason))
    stray = set().union(*(off_row(r) for r in rows.values())) if rows else set()
    for f in out:
        if f.path in stray:
            f.conf = round(f.conf * 0.5, 3)
            f.reason = (f.reason + "; " if f.reason else "") + "not on the same line as the rest of its row"
    for name in invalid:   # dropped fields that vanished entirely from the dump (e.g. lists)
        if not any(f.path.split(".")[0] == name for f in out):
            out.append(FieldScore(name, None, 0.0, reason="never validated"))
    return out


def context_line(text: str, *values: str | None) -> str:
    """The page line where a value is printed: the evidence kept with a correction."""
    for v in values:
        for r in renderings(v) if v else []:
            key = norm(r)
            line = next((ln for ln in text.splitlines() if key and key in norm(ln)), None)
            if line:
                return line.strip()[:200]
    return ""
