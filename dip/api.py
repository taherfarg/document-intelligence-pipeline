"""HTTP API: upload a PDF, get schema-validated data with per-field confidence, review the doubtful fields.

    fastapi dev          # http://127.0.0.1:8000/review  (API docs at /docs)
"""
import json
import sqlite3
from collections.abc import Iterator
from pathlib import Path as FilePath
from typing import Annotated

import pymupdf
from fastapi import Depends, FastAPI, HTTPException, Path, Query, Response, UploadFile
from fastapi.responses import HTMLResponse, RedirectResponse
from pydantic import BaseModel, ValidationError

from dip import store
from dip.confidence import context_line, score
from dip.extract import extract, load_schema
from dip.pdf import render

MAX_BYTES = 25 * 1024 * 1024
SCHEMA_PACKAGE = "schemas."
REVIEW_DPI = 110   # page images for the review screen; boxes are in PDF points (× REVIEW_DPI/72)
REVIEW_HTML = FilePath(__file__).with_name("review.html")

app = FastAPI(title="Document Intelligence Pipeline")


def get_db() -> Iterator[sqlite3.Connection]:
    con = store.connect()
    try:
        yield con
    finally:
        con.close()


DbDep = Annotated[sqlite3.Connection, Depends(get_db)]


class FieldOut(BaseModel):
    id: int
    path: str
    value: str | None
    conf: float
    page: int | None
    bbox: list[float] | None
    reason: str
    status: str


class DocumentOut(BaseModel):
    id: int
    filename: str
    schema_name: str
    data: dict | None
    attempts: int
    seconds: float
    pages: int
    created: str
    needs_review: int
    fields: list[FieldOut]


class DocumentSummary(BaseModel):
    id: int
    filename: str
    schema_name: str
    created: str
    needs_review: int


def _resolve_schema(path: str) -> type[BaseModel]:
    """Only Pydantic classes from the schemas package: the name comes from the request."""
    if not path.startswith(SCHEMA_PACKAGE) or path.count(":") != 1:
        raise HTTPException(400, f"schema must look like '{SCHEMA_PACKAGE}module:Class'")
    try:
        cls = load_schema(path)
    except (ImportError, AttributeError):
        raise HTTPException(400, f"unknown schema {path!r}") from None
    if not (isinstance(cls, type) and issubclass(cls, BaseModel)):
        raise HTTPException(400, f"{path!r} is not a Pydantic model")
    return cls


def _out(doc: dict) -> DocumentOut:
    return DocumentOut(**{**doc, "schema_name": doc["schema"]})


@app.post("/documents", status_code=201)
def create_document(
    file: UploadFile,
    db: DbDep,
    schema: Annotated[str, Query(description="module:Class inside the schemas package")] = "schemas.invoice:Invoice",
) -> DocumentOut:
    cls = _resolve_schema(schema)
    pdf = file.file.read(MAX_BYTES + 1)
    if len(pdf) > MAX_BYTES:
        raise HTTPException(413, "PDF larger than 25 MB")
    if not pdf.startswith(b"%PDF"):
        raise HTTPException(400, "not a PDF")
    try:
        pymupdf.open(stream=pdf).close()
    except Exception:
        raise HTTPException(400, "unreadable PDF") from None
    res = extract(pdf, cls, store.recent_corrections(db, schema))
    scores = score(res.data, res.pages, res.invalid) if res.data else []
    data = res.data.model_dump(mode="json") if res.data else None
    text = "\n".join(p.text for p in res.pages)
    doc_id = store.save(db, file.filename or "upload.pdf", schema, pdf, data, res.raw, res.attempts, res.seconds,
                        scores, text, len(res.pages))
    return _out(store.get(db, doc_id))


@app.get("/documents")
def list_documents(db: DbDep) -> list[DocumentSummary]:
    return [DocumentSummary(**{**d, "schema_name": d["schema"]}) for d in store.list_docs(db)]


@app.get("/documents/{doc_id}")
def get_document(doc_id: int, db: DbDep) -> DocumentOut:
    doc = store.get(db, doc_id)
    if not doc:
        raise HTTPException(404, "document not found")
    return _out(doc)


@app.get("/documents/{doc_id}/pages/{page}.png", response_class=Response,
         responses={200: {"content": {"image/png": {}}}})
def page_image(doc_id: int, page: Annotated[int, Path(ge=0)], db: DbDep) -> Response:
    pdf = store.get_pdf(db, doc_id)
    if pdf is None:
        raise HTTPException(404, "document not found")
    if page >= pymupdf.open(stream=pdf).page_count:
        raise HTTPException(404, "page not found")
    return Response(render(pdf, page, REVIEW_DPI), media_type="image/png")


class FieldUpdate(BaseModel):
    value: str | None


def _set_path(data: dict, path: str, value):
    *parents, last = [int(k) if k.isdigit() else k for k in path.split(".")]
    node = data
    for k in parents:
        node = node[k]
    node[last] = value


def _get_path(data: dict, path: str):
    node = data
    for k in path.split("."):
        node = node[int(k)] if k.isdigit() else node[k]
    return node


@app.post("/fields/{field_id}")
def review_field(field_id: int, update: FieldUpdate, db: DbDep) -> DocumentOut:
    """Accept a field (same value) or correct it. The whole document is re-validated by its schema."""
    field = store.get_field(db, field_id)
    if not field:
        raise HTTPException(404, "field not found")
    if field["data"] is None:
        raise HTTPException(409, "document has no extracted data")
    data = json.loads(field["data"])
    value = update.value.strip() if update.value and update.value.strip() else None
    try:
        _set_path(data, field["path"], value)
        model = _resolve_schema(field["schema"]).model_validate(data)
    except (KeyError, IndexError, TypeError):
        raise HTTPException(422, f"field {field['path']!r} no longer exists in the data") from None
    except ValidationError as e:
        raise HTTPException(422, "; ".join(f"{'.'.join(map(str, x['loc']))}: {x['msg']}" for x in e.errors())) from None
    data = model.model_dump(mode="json")
    stored = _get_path(data, field["path"])           # normalized, e.g. "٣٬٩٤٠٫٤٤" → "3940.44"
    stored = None if stored is None else str(stored)
    store.update_field(db, field, stored, data, context_line(field["text"], stored, field["value"]))
    if hasattr(model, "checks"):
        store.clear_passing_checks(db, field["doc_id"], [k for k, ok in model.checks().items() if ok])
    return _out(store.get(db, field["doc_id"]))


@app.get("/", include_in_schema=False)
def root() -> RedirectResponse:
    return RedirectResponse("/review")


@app.get("/review", response_class=HTMLResponse, include_in_schema=False)
def review_page() -> str:
    return REVIEW_HTML.read_text(encoding="utf-8")
