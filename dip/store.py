"""SQLite storage: documents (PDF + extracted data) and their scored fields."""
import json
import os
import sqlite3
from pathlib import Path

from dip.confidence import THRESHOLD, FieldScore

DB = os.environ.get("DIP_DB", "data/dip.db")

SCHEMA = """
create table if not exists documents (
    id integer primary key,
    filename text not null,
    schema text not null,
    pdf blob not null,
    data text,              -- validated JSON, null if extraction failed
    raw text not null,      -- last model output
    text text not null default '',  -- page text in reading order (context for corrections)
    attempts integer not null,
    seconds real not null,
    pages integer not null default 1,
    created text not null default current_timestamp
);
create table if not exists fields (
    id integer primary key,
    doc_id integer not null references documents(id) on delete cascade,
    path text not null,
    value text,
    conf real not null,
    page integer,
    bbox text,              -- JSON [x0, y0, x1, y1] in PDF points
    reason text not null default '',
    status text not null check (status in ('auto', 'review', 'accepted', 'corrected')),
    unique (doc_id, path)
);
-- Every human fix. Feeds the extraction prompt (few-shot) and is the dataset for a later fine-tune.
create table if not exists corrections (
    id integer primary key,
    doc_id integer not null references documents(id) on delete cascade,
    schema text not null,
    path text not null,         -- "line_items.2.unit_price"
    field text not null,        -- "line_items.N.unit_price": the same field across documents
    old text,
    new text,
    context text not null,      -- page text line around the value
    created text not null default current_timestamp
);
"""


def connect(path: str | None = None) -> sqlite3.Connection:
    path = path or DB
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    con = sqlite3.connect(path, check_same_thread=False)
    con.row_factory = sqlite3.Row
    con.execute("pragma foreign_keys = on")
    con.executescript(SCHEMA)
    return con


def save(con, filename: str, schema: str, pdf: bytes, data: dict | None, raw: str, attempts: int,
         seconds: float, scores: list[FieldScore], text: str = "", pages: int = 1) -> int:
    with con:
        doc_id = con.execute(
            "insert into documents (filename, schema, pdf, data, raw, text, attempts, seconds, pages)"
            " values (?,?,?,?,?,?,?,?,?)",
            (filename, schema, pdf, json.dumps(data, ensure_ascii=False) if data is not None else None,
             raw, text, attempts, seconds, pages)).lastrowid
        con.executemany(
            "insert into fields (doc_id, path, value, conf, page, bbox, reason, status) values (?,?,?,?,?,?,?,?)",
            [(doc_id, s.path, s.value, s.conf, s.page, json.dumps(s.bbox) if s.bbox else None, s.reason,
              "auto" if s.conf >= THRESHOLD else "review") for s in scores])
    return doc_id


def _field(row) -> dict:
    return {**dict(row), "bbox": json.loads(row["bbox"]) if row["bbox"] else None}


def get(con, doc_id: int) -> dict | None:
    doc = con.execute("select id, filename, schema, data, attempts, seconds, pages, created from documents where id = ?",
                      (doc_id,)).fetchone()
    if not doc:
        return None
    fields = [_field(r) for r in con.execute(
        "select id, path, value, conf, page, bbox, reason, status from fields where doc_id = ? order by id", (doc_id,))]
    return {**dict(doc), "data": json.loads(doc["data"]) if doc["data"] else None, "fields": fields,
            "needs_review": sum(f["status"] == "review" for f in fields)}


def list_docs(con) -> list[dict]:
    return [dict(r) for r in con.execute(
        """select d.id, d.filename, d.schema, d.created,
                  count(f.id) filter (where f.status = 'review') as needs_review
           from documents d left join fields f on f.doc_id = d.id
           group by d.id order by d.id desc""")]


def get_pdf(con, doc_id: int) -> bytes | None:
    row = con.execute("select pdf from documents where id = ?", (doc_id,)).fetchone()
    return row["pdf"] if row else None


def get_field(con, field_id: int) -> dict | None:
    row = con.execute(
        """select f.id, f.doc_id, f.path, f.value, f.status, d.schema, d.data, d.text
           from fields f join documents d on d.id = f.doc_id where f.id = ?""", (field_id,)).fetchone()
    return dict(row) if row else None


def update_field(con, field: dict, value: str | None, data: dict, context: str) -> None:
    """Apply a reviewer's decision: same value → accepted; new value → corrected + logged."""
    changed = value != field["value"]
    with con:
        con.execute("update fields set value = ?, status = ? where id = ?",
                    (value, "corrected" if changed else "accepted", field["id"]))
        con.execute("update documents set data = ? where id = ?",
                    (json.dumps(data, ensure_ascii=False), field["doc_id"]))
        if changed:
            con.execute(
                "insert into corrections (doc_id, schema, path, field, old, new, context) values (?,?,?,?,?,?,?)",
                (field["doc_id"], field["schema"], field["path"], generic_path(field["path"]),
                 field["value"], value, context))


def generic_path(path: str) -> str:
    return ".".join("N" if p.isdigit() else p for p in path.split("."))


def recent_corrections(con, schema: str, n: int = 8) -> list[dict]:
    """Latest distinct fixes for a schema, newest first."""
    return [dict(r) for r in con.execute(
        """select field, old, new, context from corrections where id in (
               select max(id) from corrections where schema = ? group by field, coalesce(new, ''))
           order by id desc limit ?""", (schema, n))]


def clear_passing_checks(con, doc_id: int, passing: list[str]) -> None:
    """Fields flagged only by a cross-check that now passes go back to auto (e.g. the rest of a fixed row)."""
    rows = con.execute("select id, path from fields where doc_id = ? and status = 'review' and reason = 'cross-check failed'",
                       (doc_id,)).fetchall()
    ids = [r["id"] for r in rows if any(r["path"] == k or r["path"].startswith(k + ".") for k in passing)]
    with con:
        con.executemany("update fields set status = 'auto', reason = 'cross-check passes after review' where id = ?",
                        [(i,) for i in ids])
