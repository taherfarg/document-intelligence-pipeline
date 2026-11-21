"""Fixes for Arabic text pulled out of PDFs.

PDF text layers store glyphs where they are drawn, not in reading order, and
extractors only half-fix Arabic (MuPDF orders letters inside a word but leaves
word order left-to-right and flips Eastern-Arabic digit runs). So pdf.py sorts
characters by x-position (true visual order) and `visual_to_logical` rebuilds
reading order. `clean` then folds presentation-form glyphs (ﻣﺮﺣﺒﺎ) to base letters.
"""
import re
import unicodedata

# Arabic *letters* (and marks). Arabic-Indic digits U+0660-066D / U+06F0-06F9 are left
# out on purpose: inside RTL text numbers still run left-to-right.
_L = "؀-ٟٮ-ۯۺ-ۿݐ-ݿﭐ-﷿ﹰ-﻿"
_AR_RE = re.compile(f"[{_L}]")
_LATIN_RE = re.compile("[A-Za-z]")
# An LTR run starts and ends on a Latin letter or digit; punctuation at its edges belongs to the RTL text.
_AN = "٠-٭۰-۹"  # Eastern digits and their separators/percent
_S = "A-Za-z0-9%" + _AN
_LTR_RUN = re.compile(f"[{_S}](?:[^{_L}]*[{_S}])?")
_AR_SEG = re.compile(f"[{_L}{_AN}](?:[^A-Za-z0-9]*[{_L}{_AN}])?")
_MIRROR = str.maketrans("()[]{}<>", ")(][}{><")
_DIGITS = str.maketrans("٠١٢٣٤٥٦٧٨٩۰۱۲۳۴۵۶۷۸۹٫٬", "01234567890123456789.,")
_TATWEEL = "ـ"
_DIACRITICS = re.compile("[ً-ٰٟۖ-ۭ]")


def _rtl_to_logical(vis: str) -> str:
    rev = vis[::-1].translate(_MIRROR)
    # Latin words and numbers got reversed too; flip each LTR run back.
    return _LTR_RUN.sub(lambda m: m.group()[::-1].translate(_MIRROR), rev)


def visual_to_logical(vis: str, rtl: bool) -> str:
    """Reading order from left-to-right visual order.

    rtl=True: the line is an Arabic paragraph. rtl=False: an English line that may
    contain Arabic segments, which are reversed in place.
    ponytail: simplified bidi (no embedding levels); good for document lines, not
    for deeply nested mixed text.
    """
    if rtl:
        return _rtl_to_logical(vis)
    return _AR_SEG.sub(lambda m: _rtl_to_logical(m.group()), vis)


def arabic_dominant(text: str) -> bool:
    return len(_AR_RE.findall(text)) > len(_LATIN_RE.findall(text))


def clean(text: str) -> str:
    """Base letters instead of presentation forms (and ﻻ → لا), no tatweel."""
    return unicodedata.normalize("NFKC", text).replace(_TATWEEL, "")


def to_ascii_digits(text: str) -> str:
    return text.translate(_DIGITS)


_DEC_COMMA = re.compile(r"(\d),(\d{2})(?!\d)")


def fix_decimal_comma(text: str) -> str:
    """OCR reads the Arabic decimal mark ٫ as a comma: 3,940,44 → 3,940.44.

    ponytail: assumes 2-decimal amounts; a real "1,05" list would be misread.
    """
    return _DEC_COMMA.sub(r"\1.\2", to_ascii_digits(text))


def match_key(text: str) -> str:
    """Aggressive form for comparing values: no diacritics, ASCII digits, folded alef/ya/ta."""
    t = _DIACRITICS.sub("", fix_decimal_comma(clean(text)))
    t = t.translate(str.maketrans("أإآٱىة", "اااايه"))
    return " ".join(t.casefold().split())


def has_arabic(text: str) -> bool:
    return bool(_AR_RE.search(text))


def garble_ratio(text: str) -> float:
    """Share of chars that mean the font had no Unicode mapping."""
    chars = [c for c in text if not c.isspace()]
    if not chars:
        return 0.0
    bad = sum(c == "�" or "" <= c <= "" or unicodedata.category(c) == "Cc" for c in chars)
    return bad / len(chars)
