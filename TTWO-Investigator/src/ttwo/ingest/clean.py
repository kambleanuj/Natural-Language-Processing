"""Cleaning stage: raw stores -> data/processed/<version>/docs.jsonl.

Rules:
  * raw data is only read, never changed (CLAUDE.md rule 7);
  * every change is a small, named, counted fix, so the report can say exactly what was done;
  * cleaning works page by page and recomputes page offsets, so a chunk can still say
    "page 3 of the Q2 FY27 deck";
  * incremental: a document is processed once per (doc_id, raw text hash); re-running only
    adds new or changed documents. A new cleaning version gets a new folder.

The fixes were chosen from what is actually in our data (checked 2026-12-11):
  spaced_numbers   "$ 1 , 4 9 7"   -> "$1,497"    (letter-spaced slide text, 8 decks)
  spaced_to        "$1,420 T O $1,470" -> "... TO ..."
  ocr_Ql           "Ql FY25"       -> "Q1 FY25"   ("Ql" is never a real word)
  ocr_paren_space  "$( 2.08)"      -> "$(2.08)"
  ocr_bullet       "¢ Net ..."     -> "• Net ..." (OCR reads the bullet as a cent sign)
  hyphen_break     "Take-\\nTwo"   -> "Take-Two"   (the hyphen is kept: all cases seen are
                                                   real compounds like in-game, Non-GAAP)
  toc_link         repeated "Table of Contents" lines in SEC filings (page navigation links)
  ligature         PDF ligature characters "ﬁ" "ﬂ" ... -> "fi" "fl" (v2)
News articles get extra steps (print lines, article span, boilerplate): see news_clean.py.
Deliberately NOT fixed: "Qs"/"Qa" (could be Q2 or Q3, guessing would invent facts) and OCR
garbage on picture-heavy slides (kept; retrieval will just rarely match it).
"""
from __future__ import annotations

import argparse
import csv
import json
import re
import sys
from collections import Counter
from datetime import date
from pathlib import Path

from ttwo.collect.common import normalize_text, sha256_text
from ttwo.collect.take_two_ir import identify
from ttwo.ingest import news_clean

CLEAN_VERSION = "clean_v3"   # v2: + ligatures, + news; v3 (2026-12-11): checked news article spans
RAW_STORES = [Path("data/raw/sec/docs.jsonl"), Path("data/raw/inbox/docs.jsonl"),
              Path("data/raw/news/docs.jsonl"), Path("data/raw/news_manual/docs.jsonl")]
PROCESSED = Path("data/processed")

# ---------------------------------------------------------------- text fixes

# A run of single characters from "0-9 , . $ ( )" separated by single spaces, e.g.
# "$ 1 , 4 9 7" or "$ ( 0 . 2 9 )". To avoid gluing real neighbouring numbers together
# ("3 4" in a table), the run must start with "$" or contain "," / "." between digits,
# and have at least 4 single-character tokens.
_SPACED = re.compile(r"(?<!\S)[\d,.$()](?: [\d,.$()]){3,}(?!\S)")
_SPACED_TO = re.compile(r"(?<=[\d)]) T O (?=\$)")


_NUMBER = re.compile(r"\$?\(?\d{1,3}(?:,\d{3})*(?:\.\d+)?\)?|\$?\(?\d+(?:\.\d+)?\)?")


def _join_spaced(m: re.Match) -> str:
    """Join each spaced-out number; neighbouring numbers ("$ 1 , 4 9 7 $ 1 , 4 2 0") stay
    separate because a new group starts at every "$". A group is only joined if the result
    is a well-formed number; otherwise the original text is kept (no guessing)."""
    groups: list[list[str]] = []
    for tok in m.group().split(" "):
        if tok == "$" or not groups:
            groups.append([tok])
        else:
            groups[-1].append(tok)
    out = []
    for g in groups:
        joined = "".join(g)
        ok = _NUMBER.fullmatch(joined) and (joined.startswith("$") or re.search(r"\d[,.]\d", joined))
        out.append(joined if ok else " ".join(g))
    return " ".join(out)


def clean_page(text: str, stats: Counter) -> str:
    def sub(name: str, pattern, repl, s: str, flags=0) -> str:
        new, n = re.subn(pattern, repl, s, flags=flags)
        if n:
            stats[name] += n
        return new

    lig = sum(text.count(c) for c in "ﬁﬂﬀﬃﬄﬅﬆ")
    if lig:
        text = text.translate(news_clean.LIGATURES)
        stats["ligature"] += lig
    before = text
    text = _SPACED.sub(_join_spaced, text)
    if text != before:
        stats["spaced_numbers"] += sum(1 for m in _SPACED.finditer(before) if _join_spaced(m) != m.group())
    text = sub("spaced_to", _SPACED_TO, " TO ", text)
    text = sub("ocr_Ql", r"\bQl\b", "Q1", text)
    text = sub("ocr_paren_space", r"\$\( (?=\d)", "$(", text)
    text = sub("ocr_bullet", r"(?m)^¢ ", "• ", text)
    text = sub("hyphen_break", r"(?<=\w)-\n(?=\w)", "-", text)
    return normalize_text(text)


def drop_repeated_toc(text: str, stats: Counter) -> str:
    """Keep the first 'Table of Contents' line (the real one), drop the navigation repeats."""
    seen = False
    out = []
    for line in text.split("\n"):
        if line.strip() == "Table of Contents":
            if seen:
                stats["toc_link"] += 1
                continue
            seen = True
        out.append(line)
    return "\n".join(out)


# ---------------------------------------------------------------- pages

def split_pages(doc: dict) -> list[tuple[int | None, str]]:
    """[(page_number or None, page_text)] using meta.page_starts from the importer."""
    text = doc["text"]
    starts = doc.get("meta", {}).get("page_starts")
    if not starts:
        return [(None, text)]
    spans = [(i + 1, s) for i, s in enumerate(starts) if s is not None]
    pages = []
    for k, (num, s) in enumerate(spans):
        e = spans[k + 1][1] if k + 1 < len(spans) else len(text)
        pages.append((num, text[s:e].strip()))
    return pages


# ---------------------------------------------------------------- metadata

def fiscal_year(d: str) -> int | None:
    """Take-Two's fiscal year ends March 31: 2025-05-02 is in FY2026."""
    try:
        y, m = int(d[:4]), int(d[5:7])
    except (ValueError, TypeError):
        return None
    return y + 1 if m >= 4 else y


def quarter_of_period_end(d: str) -> str | None:
    """Period end date of a 10-Q/10-K -> 'Q1 FY2025' style label."""
    try:
        dt = date.fromisoformat(d[:10])
    except ValueError:
        return None
    q = {6: 1, 9: 2, 12: 3, 3: 4}.get(dt.month)
    return f"Q{q} FY{fiscal_year(d)}" if q else None


def reported_quarter_from_call_date(d: str) -> str | None:
    """Earnings calls are about the quarter that just ended (May->Q4, Aug->Q1, Nov->Q2, Feb->Q3)."""
    try:
        m = int(d[5:7])
    except (ValueError, TypeError):
        return None
    q = {5: 4, 8: 1, 11: 2, 2: 3}.get(m)
    if q is None:
        return None
    # the quarter ended in the month before/around the call; its fiscal year:
    fy = fiscal_year(d) if q != 4 else int(d[:4])
    return f"Q{q} FY{fy}"


def doc_metadata(doc: dict) -> dict:
    """Normalised metadata shared by all source types (used by retrieval filters later)."""
    st, meta, title = doc["source_type"], doc.get("meta", {}), doc.get("title", "")
    out = {"source_family": "news" if st == "news_article" else
           "sec" if st == "sec_filing" else "company_ir",
           "doc_type": st, "reported_period": None, "period_source": None,
           "fiscal_year_published": fiscal_year(doc.get("published", ""))}
    if st == "sec_filing":
        form, role = meta.get("form", ""), meta.get("role", "")
        out["doc_type"] = form if role == "primary" else f"{form}/{role.upper()}"
        if form in ("10-Q", "10-K") and role == "primary":
            out["reported_period"] = quarter_of_period_end(meta.get("period", ""))
            out["period_source"] = "sec period of report"
        elif role == "ex-99.1":
            hit = identify(doc["text"][:3000])
            if hit and hit[1] == "earnings_release":
                out["reported_period"], out["period_source"] = hit[0], "text of release"
    elif st.startswith("company_"):
        out["doc_type"] = st.removeprefix("company_")
        m = re.match(r"Q([1-4]) (\d{4})\b", title)
        if m:
            out["reported_period"], out["period_source"] = f"Q{m.group(1)} FY{m.group(2)}", "title"
        else:
            out["reported_period"] = reported_quarter_from_call_date(doc.get("published", ""))
            out["period_source"] = "derived from call date" if out["reported_period"] else None
    elif st == "news_article":
        m = re.search(r"event=(E\d+)", meta.get("notes", ""))
        out["event"] = meta.get("event") or (m.group(1) if m else None)
    return out


# ---------------------------------------------------------------- corrections

def load_corrections(raw_dirs: list[Path]) -> dict[str, list[dict]]:
    by_doc: dict[str, list[dict]] = {}
    for d in raw_dirs:
        p = d / "corrections.jsonl"
        if p.exists():
            for line in p.read_text(encoding="utf-8").splitlines():
                if line.strip():
                    c = json.loads(line)
                    by_doc.setdefault(c["doc_id"], []).append(c)
    return by_doc


def apply_corrections(doc: dict, corrections: list[dict]) -> list[dict]:
    applied = []
    for c in corrections:
        target = doc
        *path, last = c["field"].split(".")
        for key in path:
            target = target.setdefault(key, {})
        if target.get(last) == c["old"]:
            target[last] = c["new"]
            applied.append({"field": c["field"], "reason": c["reason"]})
    return applied


# ---------------------------------------------------------------- one document

def clean_doc(raw: dict, corrections: list[dict] | None = None,
              news_ctx: dict | None = None) -> tuple[dict, Counter]:
    doc = json.loads(json.dumps(raw))          # deep copy: never touch the raw record
    stats: Counter = Counter()
    applied = apply_corrections(doc, corrections or [])

    pages = split_pages(doc)
    news_info = None
    if doc["source_type"] == "news_article" and news_ctx is not None:
        pages, news_info = news_clean.select_news_lines(
            pages, doc, news_ctx["spans"], news_ctx["repeats"].get(doc["publisher"], set()), stats)
    cleaned, starts, pos = [], [], 0
    for num, ptxt in pages:
        c = clean_page(ptxt, stats)
        if doc["source_type"] == "sec_filing":
            c = drop_repeated_toc(c, stats)
        if not c:
            continue
        if cleaned:
            pos += 2                            # the "\n\n" page separator
        starts.append({"page": num, "start": pos})
        cleaned.append(c)
        pos += len(c)
    text = "\n\n".join(cleaned)

    meta = doc.get("meta", {})
    meta.pop("page_starts", None)               # raw offsets no longer match; see clean.pages
    doc.update({
        "text": text,
        "meta": meta,
        "norm": doc_metadata(raw),
        "clean": {"version": CLEAN_VERSION, "raw_sha256": raw["content_sha256"],
                  "clean_sha256": sha256_text(text), "pages": starts,
                  "fixes": dict(stats), "corrections": applied,
                  "chars_raw": len(raw["text"]), "chars_clean": len(text)},
    })
    if news_info:
        doc["clean"]["news"] = news_info
    return doc, stats


# ---------------------------------------------------------------- the whole stage

def run(stores: list[Path], out_dir: Path) -> dict:
    out_dir.mkdir(parents=True, exist_ok=True)
    out_path = out_dir / "docs.jsonl"
    done: set[tuple[str, str]] = set()
    if out_path.exists():
        for line in out_path.read_text(encoding="utf-8").splitlines():
            d = json.loads(line)
            done.add((d["doc_id"], d["clean"]["raw_sha256"]))

    corrections = load_corrections([s.parent for s in stores])
    news_raw = [json.loads(l) for st in stores if st.exists()
                for l in st.read_text(encoding="utf-8").splitlines()
                if l.strip() and '"news_article"' in l]
    news_raw = [d for d in news_raw if d["source_type"] == "news_article"]
    # NOTE: publisher repeats depend on which pages exist now; documents cleaned earlier are not
    # re-cleaned when new pages arrive (bump CLEAN_VERSION to re-clean everything).
    news_ctx = {"spans": news_clean.load_spans(), "repeats": news_clean.publisher_repeats(news_raw)}
    report = {"version": CLEAN_VERSION, "added": 0, "already_done": 0,
              "by_source_type": Counter(), "fixes": Counter(), "corrections_applied": 0,
              "missing_period": []}
    with out_path.open("a", encoding="utf-8") as f:
        for store in stores:
            if not store.exists():
                continue
            for line in store.read_text(encoding="utf-8").splitlines():
                if not line.strip():
                    continue
                raw = json.loads(line)
                if (raw["doc_id"], raw["content_sha256"]) in done:
                    report["already_done"] += 1
                    continue
                doc, stats = clean_doc(raw, corrections.get(raw["doc_id"]), news_ctx)
                f.write(json.dumps(doc, ensure_ascii=False) + "\n")
                done.add((raw["doc_id"], raw["content_sha256"]))
                report["added"] += 1
                report["by_source_type"][raw["source_type"]] += 1
                report["fixes"].update(stats)
                report["corrections_applied"] += len(doc["clean"]["corrections"])
                if doc["norm"]["source_family"] != "news" and not doc["norm"]["reported_period"] \
                        and doc["norm"]["doc_type"] not in ("8-K", "10-K/EX-21.1"):
                    report["missing_period"].append(doc["title"])
    return report


def write_news_review(out_dir: Path, spans_csv: Path = news_clean.SPANS_CSV) -> int:
    """news_review.md for Anuj + draft rows in the spans CSV for pages that have none yet
    (existing rows, i.e. his edits, are never overwritten)."""
    docs = [json.loads(l) for l in (out_dir / "docs.jsonl").read_text(encoding="utf-8").splitlines()
            if '"news_article"' in l]
    docs = [d for d in docs if d.get("clean", {}).get("news")]
    docs.sort(key=lambda d: (int(re.sub(r"\D", "", d["norm"].get("event") or "0") or 0),
                             d["meta"].get("original_name", "")))
    lines = ["# News article spans: please check", "",
             "For each saved page the cleaner kept the text between FIRST and LAST line below.",
             "If the article really starts or ends elsewhere, edit `start_line` / `end_line` (the",
             "beginning of the correct line is enough) in `configs/cleaning/news_spans.csv` and set",
             "`status` to `checked`. Kept % = share of the printed page that survived cleaning.", ""]
    for d in docs:
        n = d["clean"]["news"]
        kept = 100 * d["clean"]["chars_clean"] / max(1, d["clean"]["chars_raw"])
        lines += [f"## {d['norm'].get('event')} | {d['publisher']} | {d['published']}",
                  f"- file: `{d['meta'].get('original_name')}`",
                  f"- span: {n['span_method']}; lines kept {n['lines_in_span']}/{n['lines_total']}; "
                  f"chars kept {kept:.0f}%",
                  f"- FIRST: `{n['span_first_line']}`", f"- LAST: `{n['span_last_line']}`",
                  f"- clean text starts: {d['text'][:160]!r}",
                  f"- clean text ends: {d['text'][-160:]!r}", ""]
    (out_dir / "news_review.md").write_text("\n".join(lines), encoding="utf-8")

    existing = news_clean.load_spans(spans_csv)
    new = [d for d in docs if d["meta"].get("original_name") not in existing]
    if new:
        spans_csv.parent.mkdir(parents=True, exist_ok=True)
        exists = spans_csv.exists()
        with spans_csv.open("a", encoding="utf-8", newline="") as f:
            w = csv.DictWriter(f, fieldnames=news_clean.SPAN_FIELDS)
            if not exists:
                w.writeheader()
            for d in new:
                n = d["clean"]["news"]
                w.writerow({"original_name": d["meta"]["original_name"],
                            "start_line": n["span_first_line"][:80], "end_line": n["span_last_line"][:80],
                            "status": "draft-auto", "note": "drafted by rule; not yet checked by Anuj"})
    return len(docs)


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description="Clean raw documents into data/processed/<version>/")
    ap.add_argument("--out", type=Path, default=PROCESSED / CLEAN_VERSION)
    a = ap.parse_args(argv)
    report = run(RAW_STORES, a.out)
    report["news_reviewed"] = write_news_review(a.out)
    print(json.dumps(report, indent=2, default=dict))
    (a.out / f"report_{date.today().isoformat()}.json").write_text(
        json.dumps(report, indent=2, default=dict), encoding="utf-8")
    return 0


if __name__ == "__main__":
    sys.exit(main())
