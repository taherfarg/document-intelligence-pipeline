"""Evaluate the pipeline on synthetic docs with known answers.

    python eval.py data/synth            # findability: truth values present in the text layer
    python eval.py data/synth --ocr      # ... with OCR on scanned pages (needs ocr_server.ps1)
    python eval.py data/synth --extract  # field accuracy + confidence calibration (needs Ollama + OCR server)
    python eval.py data/synth --cached   # same, from the saved *.pred.json / *.pages.pkl (no models needed)
    python eval.py --extract --learn --match _scan   # simulated reviewer: each wrong field becomes a
                                         # correction that later documents get in their prompt
    options: --limit N, --match TEXT (file name filter), --schema module:Class, --target 0.98,
             --workers N (documents in flight with --extract; time is then batch throughput)

Findability is the ceiling for any extractor reading that text. Extraction accuracy is per
truth field (line items by position). Calibration picks the lowest confidence threshold whose
auto-accepted fields are still >= --target precise; that's the share that needs no human.
"""
import argparse
import json
from concurrent.futures import ThreadPoolExecutor
import pickle
import time
from collections import defaultdict
from decimal import Decimal, InvalidOperation
from pathlib import Path

from dip.confidence import THRESHOLD, context_line, flatten, norm, renderings, score
from dip.ocr import ocr_pages
from dip.pdf import read_pdf
from dip.store import generic_path

PAGE_SEP = chr(10)


def recent(learned: list[dict], n: int = 8) -> list[dict]:
    """Same selection as store.recent_corrections: newest distinct (field, value) fixes."""
    seen, out = set(), []
    for c in reversed(learned):
        if (c["field"], c["new"]) not in seen:
            seen.add((c["field"], c["new"]))
            out.append(c)
    return out[:n]


def findable(value: str, text: str) -> bool:
    return any(norm(r) in text for r in renderings(value))


def same(pred: str | None, truth: str) -> bool:
    if pred is None:
        return False
    try:
        return Decimal(norm(pred)) == Decimal(truth)
    except InvalidOperation:
        return norm(pred) == norm(truth)


def calibrate(pairs: list[tuple[float, bool]], target: float) -> tuple[float, float, float]:
    """(threshold, share auto-accepted, precision of auto) for the lowest threshold meeting target."""
    best = (1.01, 0.0, 1.0)
    for t in sorted({c for c, _ in pairs}, reverse=True):
        auto = [ok for c, ok in pairs if c >= t]
        prec = sum(auto) / len(auto)
        if prec >= target:
            best = (t, len(auto) / len(pairs), prec)
    return best


def at(pairs, t):
    auto = [ok for c, ok in pairs if c >= t]
    return len(auto) / len(pairs), (sum(auto) / len(auto) if auto else 1.0)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("folder", nargs="?", default="data/synth")
    ap.add_argument("--ocr", action="store_true")
    ap.add_argument("--extract", action="store_true")
    ap.add_argument("--cached", action="store_true")
    ap.add_argument("--limit", type=int)
    ap.add_argument("--schema", default="schemas.invoice:Invoice")
    ap.add_argument("--target", type=float, default=0.98)
    ap.add_argument("--learn", action="store_true")
    ap.add_argument("--match", default="")
    ap.add_argument("--workers", type=int, default=1)
    a = ap.parse_args()
    extracting = a.extract or a.cached
    if extracting:
        from dip.extract import extract, load_schema, salvage
        schema = load_schema(a.schema)

    hits, totals = defaultdict(int), defaultdict(int)
    misses, pairs, risky = [], [], []
    secs, n_pages, n_docs, failed, attempts, flagged = 0.0, 0, 0, 0, 0, []
    learned: list[dict] = []   # --learn: corrections so far, newest last
    files = [f for f in sorted(Path(a.folder).glob("*.truth.json")) if a.match in f.name][:a.limit]
    done = {}   # --workers > 1: extract concurrently up front (not with --learn, which is sequential by nature)
    wall = time.perf_counter()
    if a.extract and a.workers > 1 and not a.learn:
        srcs = [str(f).replace(".truth.json", ".pdf") for f in files]
        with ThreadPoolExecutor(a.workers) as pool:
            done = dict(zip(srcs, pool.map(lambda src: extract(src, schema), srcs)))
    for tf in files:
        truth = json.loads(tf.read_text(encoding="utf-8"))
        meta = truth.pop("meta")
        src = str(tf).replace(".truth.json", ".pdf")
        pred_f, pages_f = Path(src.replace(".pdf", ".pred.json")), Path(src.replace(".pdf", ".pages.pkl"))
        group = f"{meta['lang']:5} {'scan' if meta['scanned'] else 'digital'}"
        t0 = time.perf_counter()
        if extracting:
            if a.cached:
                pages = pickle.loads(pages_f.read_bytes())
                data, invalid = salvage(schema, pred_f.read_text(encoding="utf-8"))
            else:
                res = done.get(src) or extract(src, schema, recent(learned) if a.learn else ())
                pages, data, invalid, attempts = res.pages, res.data, res.invalid, attempts + res.attempts
                if not a.learn:   # keep the cache as the no-feedback baseline
                    pred_f.write_text(res.raw, encoding="utf-8")
                    pages_f.write_bytes(pickle.dumps(pages))
            failed += data is None
            flagged += [f"{meta['id']}.{f}" for f in invalid]
            scores = {s.path: s for s in score(data, pages, invalid)} if data else {}
            pred = {p: s.value for p, s in scores.items()}
        else:
            pages = read_pdf(src)
            if a.ocr:
                ocr_pages(src, pages)
            text = norm("\n".join(p.text for p in pages))
        secs += time.perf_counter() - t0
        n_pages += len(pages)
        n_docs += 1
        for f, v in flatten(truth):
            if v is None:
                continue
            ok = same(pred.get(f), v) if extracting else findable(v, text)
            for g in (group, "ALL"):
                hits[g] += ok
                totals[g] += 1
            if extracting:
                conf = scores[f].conf if f in scores else 0.0
                pairs.append((conf, ok))
                if not ok and conf >= THRESHOLD:
                    risky.append(f"{meta['id']}  {f}: truth {v!r}, got {pred.get(f)!r}, conf {conf}")
            if a.learn and not ok:   # the reviewer fixes it; later documents see the fix
                learned.append({"field": generic_path(f), "old": pred.get(f), "new": v,
                                "context": context_line(PAGE_SEP.join(p.text for p in pages), v, pred.get(f))})
            if not ok and (extracting or a.ocr or not meta["scanned"]):
                misses.append(f"{meta['id']}  {f}: truth {v!r}" + (
                    f", got {pred.get(f)!r}, conf {scores[f].conf if f in scores else 0.0}" if extracting else ""))

    print(f"{'group':14} {'fields':>6}  {'accuracy' if extracting else 'findable'}")
    for g in sorted(totals):
        print(f"{g:14} {totals[g]:6}  {hits[g] / totals[g]:7.1%}")
    print(f"\n{n_docs} docs, {n_pages} pages" + ("" if a.cached or done else f", {secs / n_pages:.2f} s/page") + (
        f" (batch throughput, {a.workers} workers: {(time.perf_counter() - wall) / n_pages:.2f} s/page)" if done else ""))
    if a.learn:
        print(f"corrections fed forward: {len(learned)}")
    if extracting:
        if not a.cached:
            print(f"mean attempts {attempts / n_docs:.2f}")
        print(f"docs with data: {n_docs - failed}/{n_docs}; fields dropped as invalid (→ review): {flagged or 0}")
        t, share, prec = calibrate(pairs, a.target)
        print(f"\ncalibrated threshold {t:.3f} for >= {a.target:.0%} precision: "
              f"{share:.1%} of fields auto-accepted, {prec:.1%} of those correct")
        share, prec = at(pairs, THRESHOLD)
        wrong = [c for c, ok in pairs if not ok]
        print(f"current THRESHOLD {THRESHOLD}: {share:.1%} auto-accepted, {prec:.1%} correct; "
              f"errors sent to review {sum(c < THRESHOLD for c in wrong)}/{len(wrong)}")
        if risky:
            print(f"\nwrong but auto-accepted at {THRESHOLD} ({len(risky)}):\n" + "\n".join(risky))
    if misses:
        print(f"\nmisses ({len(misses)}):")
        print("\n".join(misses[:40]))


if __name__ == "__main__":
    main()
