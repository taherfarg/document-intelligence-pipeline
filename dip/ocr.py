"""OCR for pages with no usable text layer (scans, garbled fonts), via Surya.

Surya 0.24 is a VLM: one full-page call returns layout blocks (label, box, reading
order) with their text as HTML (tables as <table>) and a confidence (mean token
probability). It runs on a local llama-server (llama.cpp), spawned on first use.
"""
import io

from bs4 import BeautifulSoup
from PIL import Image

from dip.arabic import clean
from dip.pdf import Page, Word, render

DPI = 192  # Surya's high-res recognition DPI
_predictor = None


def _rec():
    global _predictor
    if _predictor is None:
        from surya.recognition import RecognitionPredictor  # slow import; only when a scan shows up
        _predictor = RecognitionPredictor()
    return _predictor


def html_lines(html: str) -> list[str]:
    """Block HTML → text lines; table rows become 'cell | cell | cell'."""
    soup = BeautifulSoup(html, "html.parser")
    rows = soup.find_all("tr")
    if rows:
        return [" | ".join(c.get_text(" ", strip=True) for c in tr.find_all(["td", "th"])) for tr in rows]
    return [line for line in soup.get_text("\n", strip=True).splitlines() if line.strip()]


def ocr_pages(src, pages: list[Page]) -> list[Page]:
    """Replace text/words of pages that need OCR, in place. Word boxes are block boxes in PDF points.

    ponytail: block-level boxes and one confidence per page (full-page mode); switch to
    Surya block mode (per-block confidence, one request per block) if review needs finer grain.
    """
    todo = [p for p in pages if p.needs_ocr]
    if not todo:
        return pages
    images = [Image.open(io.BytesIO(render(src, p.number, DPI))).convert("RGB") for p in todo]
    scale = 72 / DPI
    for page, result in zip(todo, _rec()(images)):
        lines, words = [], []
        for b in sorted(result.blocks, key=lambda b: b.reading_order):
            if b.skipped or not b.html:
                continue
            x0, y0, x1, y1 = (v * scale for v in b.bbox)
            conf = (b.confidence or 0.0) * (0.5 if b.error else 1.0)  # error = output cut off
            block_lines = [clean(line) for line in html_lines(b.html)]
            step = (y1 - y0) / max(len(block_lines), 1)
            for i, line in enumerate(block_lines):
                # ponytail: Surya gives block boxes only; rows are assumed evenly spaced inside the block.
                bbox = (x0, y0 + i * step, x1, y0 + (i + 1) * step)
                lines.append(line)
                words += [Word(w, bbox, conf) for w in line.split() if w != "|"]
        page.text, page.words = "\n".join(lines), words
    return pages
