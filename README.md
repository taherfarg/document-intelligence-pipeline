# Document Intelligence Pipeline

Arabic and English PDFs, digital or scanned, in; data matching **any Pydantic schema** out, with a
confidence score per field, a review screen for the doubtful ones, and corrections that feed back
into extraction. Runs fully local on one 16 GB GPU.

```
PDF ─► text layer, rebuilt in reading order (Arabic-safe)      dip/pdf.py, dip/arabic.py
   └─► scanned / garbled page? ─► Surya OCR: layout, text, tables     dip/ocr.py
─► Qwen2.5-VL (Ollama): page image + text + schema ─► JSON     dip/extract.py
─► Pydantic validation, errors fed back (2 retries), bad fields dropped & flagged
─► per-field confidence: on the page? passes the schema's checks? on its row?   dip/confidence.py
─► auto-accept (≥ 0.9) or human review ─► corrections ─► next prompts           dip/api.py, dip/review.html
```

## Results

71 synthetic invoices (50 digital, 21 scanned; Arabic, English and bilingual; one and two
columns, merged-cell tables, stamps), 1,483 fields, `python eval.py --extract --workers 3`:

| | |
|---|---|
| field accuracy | **99.5%** (digital 99.8%, scanned 98.5%) |
| fields auto-accepted (confidence ≥ 0.9) | **98.9%** |
| accuracy of auto-accepted fields | **99.9%** |
| wrong fields sent to review | 6 of 8 |
| documents returning data | 71 / 71, 1.03 model calls per document |
| speed, one document at a time | ~6 s/page digital, ~10 s/page scanned |
| speed, batch of 3 in flight | **5.2 s/page** |

RTX 5060 Ti 16 GB, Qwen2.5-VL-7B (Q4, Ollama), Surya 2.5 (llama.cpp, CUDA).

**Read these numbers with care.** The invoices come from one template family in `synth/make.py`;
real documents will score lower. The 2 errors that get through
are single-letter OCR misreads (`غ`→`ف`, an extra period); see [Known gaps](#known-gaps).

## Setup (Windows)

```
uv venv -p 3.12 .venv
uv pip install -e ".[dev]"
.venv\Scripts\python -m playwright install chromium     # only for the synthetic generator
ollama pull qwen2.5vl:7b                                # extraction model
copy local.env.example local.env                        # Surya settings
```

OCR runs Surya on a local `llama-server`. Surya's own auto-start is Unix-only, so start it
yourself and keep it running (uses `llama-server` on PATH, else the copy bundled with Ollama,
with its CUDA backend wired up):

```
.\ocr_server.ps1
```

`.claude/launch.json` has the same two servers as `ocr` and `api` for Claude Code's preview.

## Demo

```
.venv\Scripts\python synth\make.py --n 50        # data/synth: PDFs + *.truth.json
.\ocr_server.ps1                                 # in its own terminal
.venv\Scripts\fastapi run                        # http://127.0.0.1:8000 → review screen
```

Upload PDFs from `data/synth` on the review screen. A good order on a fresh database:

1. `inv0012.pdf`: the model copies the section headings ("Parts / قطع") into the item
   descriptions; both are flagged "not on the same line as the rest of its row".
2. `inv0005_scan.pdf`: a price under the stamp is misread as `18154`; the whole row is flagged by
   the qty × price check. Fix it to `181.54` and press Enter: the rest of the row clears.
3. Upload `inv0012.pdf` again: with that correction in its prompt, it now comes out right
   (the corrections loop; see below for how far to trust that).

Other entry points:

```
.venv\Scripts\python -m dip.extract file.pdf schemas.invoice:Invoice    # one file → JSON
.venv\Scripts\python eval.py --extract --workers 3                       # full evaluation
.venv\Scripts\python eval.py --cached                                    # re-score saved predictions, no models
.venv\Scripts\python eval.py --extract --learn --match _scan             # corrections loop, simulated reviewer
.venv\Scripts\python eval.py --ocr                                       # text findability only
.venv\Scripts\python -m pytest                                           # 29 tests, no models needed
```

## How it works

### Arabic text from PDFs
A PDF stores glyphs where they are drawn, not in reading order. MuPDF gets the letters right
inside an Arabic word but keeps words left-to-right as drawn and flips Eastern-Arabic digit runs
(`٢٠٢٦` → `٦٢٠٢`); some producers also store presentation-form glyphs (`ﻣﺮﺣﺒﺎ`). `dip/pdf.py`
ignores the extractor's char order: it sorts each row's characters by position, splits words and
table cells by gaps, and `dip/arabic.py` rebuilds reading order (simplified bidi, one base
direction per page) and folds glyph forms to base letters.

| Arabic digital invoices | field values present in the text |
|---|---|
| plain MuPDF text | 51.1% |
| rebuilt text | 100% (currency is printed as "درهم", not "AED") |

### Scanned pages
Pages with no text layer, or a garbled one, are read by Surya: one call returns layout blocks,
reading order, tables as HTML (rows become `a | b | c`) and a confidence. OCR reads the Arabic
decimal mark `٫` as a comma, so `3,940,44` is treated as 3940.44. Field values present in the
OCR text: 0% → English 100%, bilingual 99.1%, Arabic 94.3% (all but one miss is the currency).

### Extraction
Qwen2.5-VL gets the page images (100 DPI), the reading-order text and the schema; Ollama
constrains the output to JSON. Two choices carried most of the accuracy (86–89% → 99.5%):

- **Decode with a loosened schema.** Every field required (otherwise constrained decoding lets
  the model skip optional fields: TRN and customer were always null) and no `format`/`pattern`
  (forcing `YYYY-MM-DD` while the model copies `05/02/2026` produced `0502-02-20`). The model
  copies values as printed; Pydantic validators normalize them.
- **Salvage instead of failing.** Validation errors go back to the model (2 retries); a field that
  still fails is dropped and flagged for review rather than losing the document.

Any Pydantic model is a schema (`load_schema("module:Class")`); an optional `checks()` method adds
cross-field rules (`schemas/invoice.py`: qty × price = amount per row, items sum to the subtotal,
subtotal + VAT = total).

### Per-field confidence
`conf = grounding × checks × row`:

- **grounding**: the value is found among the page's words (order ignored, Arabic-aware, small
  OCR splits tolerated), times the OCR confidence of those words. The box is kept for review.
- **checks**: halved when one of the schema's `checks()` fails for the field.
- **row**: halved when a list item's field is printed on a different line than the rest of its row.
  This catches a section heading ("Parts / قطع") copied into an item's description: 4 wrong values
  flagged, 0 correct ones, on the eval set.

Fields that never validated score 0; empty fields 0.5. Below 0.9 → review.

### Review and corrections
`/review` lists documents with open fields; page images show the doubtful fields outlined.
`POST /fields/{id}` accepts (same value) or corrects; the whole document is re-validated by its
schema first (`٣٬٩٤٠٫٤٤` is stored as `3940.44`, an invalid TRN is refused with nothing changed).
A fix that makes a cross-check pass clears the fields that were flagged only by that check.

Every fix is stored with the page line it came from, and the 8 newest distinct fixes go into the
next extraction prompt for that schema. On the 21 scans, a simulated reviewer feeding fixes forward
took errors from 6 to 4 against a deterministic no-feedback control (measured at 150 DPI). The fixed
errors were not corrected themselves; the hint showed a correctly read row, which changed how the
model read a similar table. One document, so it is evidence the loop helps, not a rate.

### API
- `POST /documents?schema=schemas.invoice:Invoice`: upload a PDF (≤ 25 MB); returns data, fields
  with `conf`, `page`, `bbox`, `status`, and `needs_review`.
- `GET /documents`, `GET /documents/{id}`, `GET /documents/{id}/pages/{n}.png`,
  `POST /fields/{id}`. OpenAPI docs at `/docs`.
- SQLite at `data/dip.db` (`DIP_DB` to override). `schema` must name a Pydantic class in the
  `schemas` package: it comes from the request, so arbitrary imports are refused.

## Known gaps

- **Single-letter OCR errors pass with high confidence.** Surya's full-page mode reports one
  confidence per page. Next step: Surya block mode with token log-probs, scoring each matched word
  by its own tokens.
- **Speed.** Per-page time is GPU-bound in two models (~3 s reading the prompt, ~3 s writing the
  JSON, +3–6 s OCR on scans). Options: let Ollama serve requests in parallel
  (`OLLAMA_NUM_PARALLEL`), a smaller VLM (Qwen2.5-VL-3B), or skipping the VLM image on clean digital
  pages. Each needs a re-run of the eval before adopting.
- **OCR boxes are per block.** Rows inside a block are assumed evenly spaced; good enough to
  highlight the right table row, not exact.
- **Bidi edge case.** In an English line, a number right after an Arabic label can land on the
  wrong side of it (the drawn order is ambiguous). Values stay intact.
- **Synthetic data only.** No real-document benchmark yet.

## Layout

```
dip/arabic.py      bidi reordering, glyph folding, digits, decimal comma, match keys
dip/pdf.py         text layer rebuilt from character positions; needs-OCR detection
dip/ocr.py         Surya OCR for scanned / garbled pages
dip/extract.py     VLM extraction, loosened decoding schema, retries, salvage, correction hints
dip/confidence.py  grounding, checks, row alignment
dip/store.py       SQLite: documents, fields, corrections
dip/api.py         FastAPI
dip/review.html    review screen (plain JS)
schemas/invoice.py example schema with validators and checks()
synth/make.py      synthetic Arabic/English/bilingual invoices + ground truth
eval.py            findability, accuracy, calibration, learning loop, throughput
ocr_server.ps1     starts Surya's llama-server on Windows
```
