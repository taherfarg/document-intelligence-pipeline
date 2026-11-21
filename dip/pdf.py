"""Read a PDF page by page: text in reading order (Arabic-safe), word boxes, and whether OCR is needed.

Text is rebuilt from character positions, not from the extractor's char order:
chars on one visual row are sorted along the text direction, split into words
and cells by gaps, then put in reading order by `visual_to_logical`.
"""
from dataclasses import dataclass, field

import pymupdf

from dip.arabic import arabic_dominant, clean, garble_ratio, has_arabic, visual_to_logical

MIN_CHARS = 20      # fewer than this → treat as scanned
MAX_GARBLE = 0.05   # share of unmapped glyphs above which the text layer is junk
WORD_GAP = 0.15     # × font size: gap that splits words
CELL_GAP = 1.5      # × font size: gap that splits table cells / columns


@dataclass
class Word:
    text: str
    bbox: tuple[float, float, float, float]  # PDF points, top-left origin
    conf: float = 1.0                         # text layer is exact; OCR words get real scores


@dataclass
class Page:
    number: int
    width: float
    height: float
    text: str
    words: list[Word] = field(default_factory=list)
    needs_ocr: bool = False
    reason: str = ""


def _open(src):
    return pymupdf.open(stream=src) if isinstance(src, bytes) else pymupdf.open(src)


def _rows(page):
    """Yield (dir, size, chars) per visual row; horizontal lines at the same height are merged."""
    horiz, other = [], []
    for b in page.get_text("rawdict")["blocks"]:
        for ln in b.get("lines", []):
            chars = [c for s in ln["spans"] for c in s["chars"]]
            if not chars:
                continue
            size = max(s["size"] for s in ln["spans"])
            item = (ln["dir"], size, chars, ln["bbox"])
            (horiz if abs(ln["dir"][1]) < 0.05 else other).append(item)
    horiz.sort(key=lambda it: (it[3][1] + it[3][3]) / 2)
    rows = []  # [ycenter, height, dir, size, chars]
    for d, size, chars, bb in horiz:
        yc, h = (bb[1] + bb[3]) / 2, bb[3] - bb[1]
        if rows and abs(yc - rows[-1][0]) < 0.5 * min(h, rows[-1][1]):
            rows[-1][3] = max(rows[-1][3], size)
            rows[-1][4] += chars
        else:
            rows.append([yc, h, d, size, chars])
    rows += [[(bb[1] + bb[3]) / 2, 0, d, size, chars] for d, size, chars, bb in other]  # stamps, rotated text
    rows.sort(key=lambda r: r[0])
    return [(d, size, chars) for _, _, d, size, chars in rows]


def _split(d, size, chars):
    """Visual order → cells → words (lists of chars)."""
    pos = lambda c: c["bbox"][0] * d[0] + c["bbox"][1] * d[1]  # noqa: E731 - projection on text direction
    end = lambda c: c["bbox"][2] * d[0] + c["bbox"][3] * d[1]  # noqa: E731
    cells, word, prev = [[]], [], None
    for c in sorted(chars, key=pos):
        gap = pos(c) - end(prev) if prev else 0
        if word and (c["c"].isspace() or gap > WORD_GAP * size):
            cells[-1].append(word)
            word = []
        if cells[-1] and gap > CELL_GAP * size:
            cells.append([])
        if not c["c"].isspace():
            word.append(c)
        prev = c
    if word:
        cells[-1].append(word)
    return [cell for cell in cells if cell]


def _page_text(page) -> tuple[str, list[Word]]:
    rows = [(d, _split(d, size, chars)) for d, size, chars in _rows(page)]
    vis = lambda w: "".join(c["c"] for c in w)  # noqa: E731
    rtl_page = arabic_dominant(" ".join(vis(w) for _, cells in rows for cell in cells for w in cell))
    lines, words = [], []
    for d, cells in rows:
        row_vis = " ".join(vis(w) for cell in cells for w in cell)
        rtl = rtl_page and has_arabic(row_vis)  # one base direction per page, like the source document
        if rtl:
            cells = cells[::-1]
        lines.append(" | ".join(clean(visual_to_logical(" ".join(vis(w) for w in cell), rtl)) for cell in cells))
        for cell in cells:
            for w in cell:
                xs = [c["bbox"] for c in w]
                words.append(Word(clean(visual_to_logical(vis(w), rtl)),
                                  (min(b[0] for b in xs), min(b[1] for b in xs), max(b[2] for b in xs), max(b[3] for b in xs))))
    return "\n".join(lines), words


def read_pdf(src) -> list[Page]:
    pages = []
    for p in _open(src):
        text, words = _page_text(p)
        chars = len("".join(text.split()))
        reason = "no text layer" if chars < MIN_CHARS else "garbled text layer" if garble_ratio(text) > MAX_GARBLE else ""
        pages.append(Page(p.number, p.rect.width, p.rect.height, text, words, bool(reason), reason))
    return pages


def render(src, page_no: int, dpi: int = 200) -> bytes:
    """PNG of one page, for OCR and the VLM."""
    return _open(src)[page_no].get_pixmap(dpi=dpi).tobytes("png")
