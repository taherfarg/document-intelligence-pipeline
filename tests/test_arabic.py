from dip.arabic import clean, fix_decimal_comma, garble_ratio, match_key, to_ascii_digits, visual_to_logical


def v2l(vis, rtl=True):
    return clean(visual_to_logical(vis, rtl))


# Strings below are written in VISUAL order: the chars as they sit on the page, left to right.

def test_rtl_words_reordered():
    # Page shows "فاتورة ضريبية"; left to right the glyphs are "ةيبيرض ةروتاف".
    assert v2l("ةيبيرض ةروتاف") == "فاتورة ضريبية"


def test_eastern_digits_stay_left_to_right():
    # "الرقم الضريبي: ١٠٠٢" drawn RTL; the number keeps its own LTR order.
    assert v2l("١٠٠٢ :يبيرضلا مقرلا") == "الرقم الضريبي: ١٠٠٢"
    assert v2l("٣٬٩٤٠٫٤٤") == "٣٬٩٤٠٫٤٤"


def test_latin_run_inside_rtl_line():
    assert v2l("INV-91709 :ةروتافلا مقر") == "رقم الفاتورة: INV-91709"
    assert v2l("4,137.46 مهرد") == "درهم 4,137.46"


def test_presentation_forms_fold_to_base_letters():
    # "مرحبا" as glyphs ﻣ ﺮ ﺣ ﺒ ﺎ, drawn right to left.
    assert v2l("ﺎﺒﺣﺮﻣ") == "مرحبا"
    assert clean("ﻻ") == "لا"


def test_arabic_segment_in_english_line():
    assert v2l("Invoice No. / ةروتافلا مقر: INV-12", rtl=False) == "Invoice No. / رقم الفاتورة: INV-12"
    assert v2l("VAT 5% / ٥٪ ةفاضملا ةميقلا ةبيرض", rtl=False) == "VAT 5% / ضريبة القيمة المضافة ٥٪"


def test_brackets_mirror():
    # RTL renderers draw mirrored glyphs, so the page shows "(١٢)" left to right.
    assert v2l("(١٢) غلبملا") == "المبلغ (١٢)"


def test_plain_english_untouched():
    assert v2l("Total: 1,050.00 AED", rtl=False) == "Total: 1,050.00 AED"


def test_clean_removes_tatweel():
    assert clean("مـــرحبا") == "مرحبا"


def test_digits_and_match_key():
    assert to_ascii_digits("١٬٠٥٠٫٥٠ ۱۲") == "1,050.50 12"
    assert match_key("الإجمالِي  ١٠٥٠") == match_key("الاجمالي 1050")
    assert match_key("فاتورة") == "فاتوره"


def test_garble_ratio():
    assert garble_ratio("hello") == 0
    assert garble_ratio("��ab") == 0.5


def test_decimal_comma_from_ocr():
    assert fix_decimal_comma("٣,٩٤٠,٤٤") == "3,940.44"
    assert fix_decimal_comma("1,050.00 | 1,050") == "1,050.00 | 1,050"
    assert match_key("١٩٧,٠٢") == match_key("197.02")
