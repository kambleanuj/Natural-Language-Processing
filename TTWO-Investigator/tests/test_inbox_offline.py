"""Offline tests for the inbox importer (synthetic files only, no network)."""
import json

import pytest

from ttwo.collect.common import JsonlStore, normalize_text
from ttwo.collect.inbox import (
    check_row, import_inbox, join_pages, pdf_pages_with_ocr, read_sources_csv, tesseract_version,
    write_template,
)


def make_pdf(pages: list[str]) -> bytes:
    """Smallest valid PDF with one line of Helvetica text per page (empty string = blank page)."""
    objs = ["<< /Type /Catalog /Pages 2 0 R >>", None,
            "<< /Type /Font /Subtype /Type1 /BaseFont /Helvetica >>"]
    kids = []
    for text in pages:
        stream = f"BT /F1 12 Tf 72 720 Td ({text}) Tj ET" if text else ""
        objs.append(f"<< /Length {len(stream)} >>\nstream\n{stream}\nendstream")
        content_no = len(objs)
        objs.append(f"<< /Type /Page /Parent 2 0 R /MediaBox [0 0 612 792] "
                    f"/Resources << /Font << /F1 3 0 R >> >> /Contents {content_no} 0 R >>")
        kids.append(f"{len(objs)} 0 R")
    objs[1] = f"<< /Type /Pages /Kids [{' '.join(kids)}] /Count {len(kids)} >>"
    out, offsets = b"%PDF-1.4\n", []
    for i, body in enumerate(objs, start=1):
        offsets.append(len(out))
        out += f"{i} 0 obj\n{body}\nendobj\n".encode("latin-1")
    xref = len(out)
    out += f"xref\n0 {len(objs) + 1}\n0000000000 65535 f \n".encode()
    out += "".join(f"{o:010d} 00000 n \n" for o in offsets).encode()
    out += f"trailer\n<< /Size {len(objs) + 1} /Root 1 0 R >>\nstartxref\n{xref}\n%%EOF\n".encode()
    return out


@pytest.mark.skipif(tesseract_version() is None, reason="tesseract not installed")
def test_ocr_reads_image_only_pdf_page(tmp_path):
    """A PDF whose page is only a picture of text (like some Take-Two decks) is read via OCR."""
    from PIL import Image, ImageDraw, ImageFont

    img = Image.new("RGB", (1700, 400), "white")
    font = ImageFont.load_default(size=72)
    ImageDraw.Draw(img).text((60, 150), "Net Bookings 1,497 million", fill="black", font=font)
    pdf = tmp_path / "image_only.pdf"
    img.save(pdf, resolution=150)                       # Pillow writes the image as a PDF page

    pages, ocr_used = pdf_pages_with_ocr(pdf)
    assert ocr_used == [0]
    assert "Net Bookings" in pages[0] and "1,497" in pages[0]
    assert pdf_pages_with_ocr(pdf, ocr=False)[0] == [""]  # no text layer without OCR


def test_join_pages_offsets_survive_normalisation():
    pages = ["Net Bookings were $1.60 billion.", "", "GAAP net revenue was $1.50 billion."]
    text, starts = join_pages(pages)
    assert starts[1] is None                      # blank page: no offset
    assert normalize_text(text) == text           # ProvenanceDoc re-normalises; must not move pages
    assert text[starts[0]:].startswith("Net Bookings")
    assert text[starts[2]:].startswith("GAAP net revenue")


def test_check_row():
    ok = {"url": "https://x.com/a", "publisher": "X", "published": "2026-11-09"}
    assert check_row(ok) == []
    assert "missing url" in check_row({**ok, "url": ""})
    assert any("YYYY-MM-DD" in p for p in check_row({**ok, "published": "09.11.2026"}))


def test_template_adds_only_new_supported_files(tmp_path):
    (tmp_path / "a.pdf").write_bytes(make_pdf(["hi"]))
    (tmp_path / "b.html").write_text("<p>x</p>")
    (tmp_path / "c.webarchive").write_text("x")   # unsupported: not added
    csv_path = tmp_path / "sources.csv"
    assert write_template(tmp_path, csv_path) == ["a.pdf", "b.html"]
    assert write_template(tmp_path, csv_path) == []          # second run adds nothing
    assert set(read_sources_csv(csv_path)) == {"a.pdf", "b.html"}


def test_import_pdf_html_txt_incremental_and_dedupe(tmp_path):
    inbox, out = tmp_path / "inbox", tmp_path / "out"
    inbox.mkdir()
    (inbox / "remarks.pdf").write_bytes(make_pdf(["Net Bookings were 1.60 billion", "", "Page three"]))
    (inbox / "article.html").write_text(
        "<html><body><script>junk()</script><p>Take-Two revenue was $1.60 billion.</p></body></html>")
    (inbox / "note.txt").write_text("Plain   text\n\n\nnote")
    (inbox / "same_text_again.txt").write_text("Plain text\n\nnote")   # same text as note.txt
    (inbox / "photo.jpg").write_bytes(b"\xff\xd8")
    (inbox / "sources.csv").write_text(
        "file,url,publisher,published,title,source_type,license_note,notes\n"
        "remarks.pdf,https://example.com/remarks.pdf,Take-Two IR,2026-11-09,Q2 FY27 remarks,"
        "company_prepared_remarks,,\n"
        "article.html,https://example.com/a,Example News,2026-11-10,,news_article,,\n")

    stats = import_inbox(inbox, out)
    assert stats["added"] == 1                     # article.html: complete metadata, no problems
    assert stats["warning"] == 2                   # remarks.pdf (blank page), note.txt (no metadata)
    assert stats["skipped"] == 1                   # same_text_again.txt: identical text
    assert stats["unsupported"] == ["photo.jpg"]

    docs = {json.loads(l)["meta"]["original_name"]: json.loads(l)
            for l in (out / "docs.jsonl").read_text().splitlines()}
    pdf = docs["remarks.pdf"]
    assert pdf["meta"]["n_pages"] == 3 and pdf["meta"]["empty_pages"] == 1
    assert pdf["text"][pdf["meta"]["page_starts"][2]:].startswith("Page three")
    assert pdf["source_type"] == "company_prepared_remarks"
    assert "junk" not in docs["article.html"]["text"]
    assert docs["note.txt"]["url"].startswith("inbox://")          # no URL given: hash identity
    assert "missing url" in docs["note.txt"]["meta"]["metadata_problems"]
    assert (out / "files" / pdf["meta"]["stored_file"]).exists()   # original kept

    again = import_inbox(inbox, out)               # incremental: nothing new the second time
    assert again["added"] == again["warning"] == 0 and again["skipped"] == 4
    assert len(JsonlStore(out / "docs.jsonl").ids) == 3
