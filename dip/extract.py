"""PDF → any Pydantic schema, via a local VLM (Ollama) that sees page images + reading-order text.

    from dip.extract import extract, load_schema
    result = extract("invoice.pdf", load_schema("schemas.invoice:Invoice"))
"""
import base64
import importlib
import json
import os
import time
from dataclasses import dataclass, field

import httpx
from pydantic import BaseModel, ValidationError

from dip.ocr import ocr_pages
from dip.pdf import Page, read_pdf, render

OLLAMA_URL = os.environ.get("OLLAMA_URL", "http://127.0.0.1:11434")
MODEL = os.environ.get("DIP_VLM", "qwen2.5vl:7b")
MAX_RETRIES = 2
MAX_IMAGES = 4   # pages sent as images; all pages go in as text
IMAGE_DPI = 100  # ~1.2k image tokens per A4 page. 150 DPI: +1.5 s/page for +0.1 pt accuracy on the 71-doc eval

SYSTEM = """You extract data from business documents in Arabic, English or both.
Return JSON that matches the schema. Rules:
- Use only values printed on the document. Missing optional field: null.
- Dates: YYYY-MM-DD. The document usually prints day/month/year.
- Numbers: plain decimals with a dot, no thousands separators, Western digits (convert ٠١٢٣٤٥٦٧٨٩; ٫ is the decimal mark).
- Currency: ISO 4217 code (درهم or د.إ → AED).
- Keep names and descriptions exactly as written, in their original language.
- The text below is the page text in reading order; table cells are separated by " | ". Check it against the images."""


@dataclass
class Extraction:
    data: BaseModel | None
    raw: str
    attempts: int
    errors: list[str] = field(default_factory=list)
    pages: list[Page] = field(default_factory=list)
    seconds: float = 0.0
    invalid: list[str] = field(default_factory=list)  # fields dropped because they never validated → review


def load_schema(path: str) -> type[BaseModel]:
    """'package.module:ClassName' → the Pydantic class."""
    module, _, name = path.partition(":")
    return getattr(importlib.import_module(module), name)


def decoding_schema(schema: type[BaseModel]) -> dict:
    """The JSON schema Ollama constrains decoding with, loosened on purpose.

    - Every property is required (null still allowed where the type allows it); otherwise
      constrained decoding lets the model skip optional fields and they all come back None.
    - No `format`/`pattern`: forcing "YYYY-MM-DD" while the model copies "05/02/2026" garbles
      the date. The model copies values as printed; Pydantic validators normalize and check them.
    """
    def walk(node):
        if isinstance(node, dict):
            node.pop("format", None)
            node.pop("pattern", None)
            if "properties" in node:
                node["required"] = list(node["properties"])
            for v in node.values():
                walk(v)
        elif isinstance(node, list):
            for v in node:
                walk(v)
        return node
    return walk(schema.model_json_schema())


def salvage(schema: type[BaseModel], raw: str) -> tuple[BaseModel | None, list[str]]:
    """After retries run out, drop the fields that still fail so one bad value doesn't lose the document.

    Dropped fields fall back to their defaults and are returned for human review. Fails (None) if a
    required field is the problem. ponytail: drops whole top-level fields (all line items for one bad
    cell); go per-path if review load shows it matters.
    """
    try:
        data = json.loads(raw)
    except json.JSONDecodeError:
        return None, []
    invalid: list[str] = []
    while True:
        try:
            return schema.model_validate(data), invalid
        except ValidationError as e:
            bad = {str(err["loc"][0]) for err in e.errors() if err["loc"]} - set(invalid)
            if not bad or not isinstance(data, dict):
                return None, invalid
            for key in bad:
                data.pop(key, None)
            invalid += sorted(bad)


def chat(messages: list[dict], schema: dict) -> str:
    r = httpx.post(f"{OLLAMA_URL}/api/chat", timeout=600, json={
        "model": MODEL, "messages": messages, "format": schema, "stream": False,
        "options": {"temperature": 0, "num_ctx": 16384}, "keep_alive": "15m"})
    r.raise_for_status()
    return r.json()["message"]["content"]


def hints_block(corrections: list[dict]) -> str:
    """Past human fixes for this schema, as prompt text (few-shot from the review loop)."""
    if not corrections:
        return ""
    lines = [f"- {c['field']}: was extracted as {c['old']!r}, correct value {c['new']!r}"
             + (f" (page text: {c['context']!r})" if c["context"] else "") for c in corrections]
    return ("\n\nReviewers corrected these mistakes on earlier documents of this kind; avoid repeating them:\n"
            + "\n".join(lines))


def extract(src, schema: type[BaseModel], corrections: list[dict] = ()) -> Extraction:
    t0 = time.perf_counter()
    pages = ocr_pages(src, read_pdf(src))
    text = "\n\n".join(f"--- page {p.number + 1} ---\n{p.text}" for p in pages)
    images = [base64.b64encode(render(src, p.number, IMAGE_DPI)).decode() for p in pages[:MAX_IMAGES]]
    messages = [
        {"role": "system", "content": SYSTEM + hints_block(list(corrections))},
        {"role": "user", "content": f"Schema:\n{json.dumps(decoding_schema(schema), ensure_ascii=False)}\n\n{text}",
         "images": images},
    ]
    errors, raw = [], ""
    for attempt in range(1, MAX_RETRIES + 2):
        raw = chat(messages, decoding_schema(schema))
        try:
            return Extraction(schema.model_validate_json(raw), raw, attempt, errors, pages, time.perf_counter() - t0)
        except ValidationError as e:
            msg = "; ".join(f"{'.'.join(map(str, err['loc']))}: {err['msg']}" for err in e.errors())
            errors.append(msg)
            messages += [{"role": "assistant", "content": raw},
                         {"role": "user", "content": f"That JSON failed validation: {msg}\nReturn the corrected JSON."}]
    data, invalid = salvage(schema, raw)
    return Extraction(data, raw, MAX_RETRIES + 1, errors, pages, time.perf_counter() - t0, invalid)


if __name__ == "__main__":
    import sys
    res = extract(sys.argv[1], load_schema(sys.argv[2] if len(sys.argv) > 2 else "schemas.invoice:Invoice"))
    print(res.data.model_dump_json(indent=1) if res.data else res.raw)
    print(f"attempts={res.attempts} {res.seconds:.1f}s invalid={res.invalid} errors={res.errors}", file=sys.stderr)
