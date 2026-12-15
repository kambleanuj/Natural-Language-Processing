"""Offline tests for the cleaning and chunking stage (synthetic documents)."""
import json
from collections import Counter

from ttwo.collect.common import ProvenanceDoc
from ttwo.ingest.chunk import chunk_doc
from ttwo.ingest.clean import (clean_doc, clean_page, quarter_of_period_end,
                               reported_quarter_from_call_date, fiscal_year, run)


def fix(s):
    return clean_page(s, Counter())


def test_spaced_numbers_from_real_slides():
    assert fix("GAAP Net Revenue $ 1 , 4 9 7 $ 1 , 4 2 0 T O $ 1 , 4 7 0") == \
        "GAAP Net Revenue $1,497 $1,420 TO $1,470"
    assert fix("GAAP EPS $ ( 0 . 2 9 ) $ ( 0 . 8 4 ) T O $ ( 0 . 7 5 )") == \
        "GAAP EPS $(0.29) $(0.84) TO $(0.75)"
    assert fix("$ 9 2 6") == "$926"


def test_real_table_numbers_are_not_glued():
    s = "PC and other 121.2 9 % 155.9 11 %\nConsole 525.2 38 % 474.4 33 %"
    assert fix(s) == s
    assert fix("Pages 1 2 3 4") == "Pages 1 2 3 4"   # no $ and no , or . -> untouched


def test_ocr_slips_and_hyphen_breaks():
    st = Counter()
    out = clean_page("Ql FY24 Ql FY25\n¢ Net Bookings\nGAAP EPS $( 2.08)\nTake-\nTwo in-\ngame\nQs FY2025", st)
    assert "Q1 FY24 Q1 FY25" in out and "• Net Bookings" in out and "$(2.08)" in out
    assert "Take-Two in-game" in out
    assert "Qs FY2025" in out                         # ambiguous: deliberately not guessed
    assert st["ocr_Ql"] == 2 and st["hyphen_break"] == 2


def test_fiscal_calendar():
    assert fiscal_year("2025-05-02") == 2026 and fiscal_year("2026-02-03") == 2026
    assert quarter_of_period_end("2024-03-31") == "Q4 FY2024"
    assert quarter_of_period_end("2026-09-30") == "Q2 FY2027"
    assert reported_quarter_from_call_date("2026-11-09") == "Q2 FY2027"
    assert reported_quarter_from_call_date("2026-05-21") == "Q4 FY2026"
    assert reported_quarter_from_call_date("2026-02-03") == "Q3 FY2026"


def make_raw(pages, **kw):
    text = "\n\n".join(pages)
    starts, pos = [], 0
    for p in pages:
        starts.append(pos)
        pos += len(p) + 2
    d = ProvenanceDoc(source_type=kw.get("source_type", "company_earnings_presentation"),
                      publisher="Take-Two", url=kw.get("url", "inbox://x"),
                      title=kw.get("title", "Q2 2027 Earnings Presentation"),
                      published="2026-11-09", license_note="test", text=text,
                      meta={"page_starts": starts, "notes": "old note"})
    return json.loads(d.to_json())


def test_clean_doc_keeps_pages_and_raw_untouched():
    raw = make_raw(["Page one $ 1 , 4 9 7", "Page two text", "Page three Ql"])
    before = json.dumps(raw)
    doc, st = clean_doc(raw, [{"doc_id": raw["doc_id"], "field": "meta.notes", "old": "old note",
                               "new": "new note", "reason": "test"}])
    assert json.dumps(raw) == before                 # raw record not modified
    assert doc["meta"]["notes"] == "new note" and doc["clean"]["corrections"]
    for p in doc["clean"]["pages"]:
        assert doc["text"][p["start"]:].startswith("Page")
    assert [p["page"] for p in doc["clean"]["pages"]] == [1, 2, 3]
    assert doc["norm"]["reported_period"] == "Q2 FY2027"
    assert doc["norm"]["fiscal_year_published"] == 2027


def test_chunks_are_exact_slices_and_respect_pages():
    para = " ".join(f"word{i}" for i in range(60))
    raw = make_raw(["\n\n".join([para] * 5), "short last page"])
    doc, _ = clean_doc(raw)
    chunks = chunk_doc(doc, target_words=130, overlap_words=60)
    assert chunks
    for c in chunks:
        assert doc["text"][c["char_start"]:c["char_end"]] == c["text"]
        assert c["n_words"] <= 130 + 20
    assert chunks[-1]["page"] == 2 and chunks[-1]["text"] == "short last page"
    page1 = [c for c in chunks if c["page"] == 1]
    assert page1[1]["char_start"] < page1[0]["char_end"]      # overlap between neighbours
    assert chunks[0]["reported_period"] == "Q2 FY2027"


def test_huge_single_line_is_split():
    line = " ".join(f"w{i}" for i in range(450))
    doc, _ = clean_doc(make_raw([line]))
    chunks = chunk_doc(doc, target_words=200, overlap_words=0)
    assert [c["n_words"] for c in chunks] == [200, 200, 50]


def test_run_is_incremental(tmp_path):
    store = tmp_path / "raw" / "docs.jsonl"
    store.parent.mkdir()
    store.write_text(json.dumps(make_raw(["a $ 9 2 6"])) + "\n")
    out = tmp_path / "proc"
    r1 = run([store], out)
    with store.open("a") as f:
        f.write(json.dumps(make_raw(["b"], url="inbox://y")) + "\n")
    r2 = run([store], out)
    assert (r1["added"], r2["added"], r2["already_done"]) == (1, 1, 1)
    assert len((out / "docs.jsonl").read_text().splitlines()) == 2


def test_heading_sticks_to_next_paragraph():
    para = " ".join(f"w{i}" for i in range(195))
    doc, _ = clean_doc(make_raw(["Forward-Looking Statements\n\n" + para]))
    chunks = chunk_doc(doc, target_words=200, overlap_words=0)
    assert len(chunks) == 1 and chunks[0]["text"].startswith("Forward-Looking Statements")
