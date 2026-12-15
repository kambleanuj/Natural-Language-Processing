"""Inbox importer: turn files saved by hand (PDF, HTML, TXT) into provenance documents.

Why this exists: many good sources (Take-Two IR PDFs, news articles) must not be scraped by a
bot, but a person may read and save them for non-commercial research. Anuj saves the files into
`data/inbox/`; this script only reads local files. It never touches the network.

The same code is the app's "upload new documents" feature (exam requirement A: incremental
addition without rebuilding).

Workflow:
  1. Save files into data/inbox/  (e.g. "Q2 FY27 prepared remarks.pdf")
  2. python -m ttwo.collect.inbox --template
       -> adds one row per new file to data/inbox/sources.csv; fill in url, publisher, date
  3. python -m ttwo.collect.inbox
       -> extracts text, copies the original file to data/raw/inbox/files/, appends to
          data/raw/inbox/docs.jsonl. Re-running skips files already imported.

Rules kept: raw files are copied, never modified; the store is append-only; exact duplicates
(same URL or same extracted text) are skipped; missing metadata is reported, not invented.
"""
from __future__ import annotations

import argparse
import csv
import hashlib
import json
import re
import shutil
import subprocess
import tempfile
from pathlib import Path

from .common import JsonlStore, ProvenanceDoc, html_to_text, normalize_text

SUPPORTED = {".pdf": "pdf", ".html": "html", ".htm": "html", ".txt": "text", ".md": "text"}
CSV_FIELDS = ["file", "url", "publisher", "published", "title", "source_type", "license_note", "notes"]
DEFAULT_LICENSE = ("Saved manually from a public web page for non-commercial academic research; "
                   "text is not redistributed (URL list only)")
_ISO_DATE = re.compile(r"^\d{4}-\d{2}-\d{2}$")
PAGE_SEP = "\n\n"   # pages are joined with a blank line; meta["page_starts"] gives offsets


# ------------------------------------------------------------------ text extraction (pure)

OCR_MIN_CHARS = 25   # a page with less text-layer text than this is treated as an image page
OCR_DPI = 300        # render resolution; Tesseract is trained on roughly 300 dpi scans


def tesseract_version() -> str | None:
    """'tesseract 5.5.5' if the tesseract program is installed, else None."""
    exe = shutil.which("tesseract")
    if not exe:
        return None
    out = subprocess.run([exe, "--version"], capture_output=True, text=True)
    return (out.stdout or out.stderr).splitlines()[0].strip()


def ocr_image(png_path: Path) -> str:
    """Run Tesseract on one image and return its text.

    How Tesseract works, in short: it finds text lines in the image, then an LSTM (a recurrent
    neural network) reads each line left to right as a sequence of character probabilities;
    the most likely character sequence (checked against an English word list) is the output.
    --psm 3 = fully automatic page layout analysis (Tesseract's default).
    """
    out = subprocess.run(["tesseract", str(png_path), "stdout", "-l", "eng", "--psm", "3"],
                         capture_output=True, text=True, check=True)
    return out.stdout


def ocr_pdf_page(path: Path, index: int) -> str:
    """Render one PDF page to an image (pypdfium2, Chrome's PDF engine) and OCR it."""
    import pypdfium2 as pdfium

    pdf = pdfium.PdfDocument(str(path))
    try:
        image = pdf[index].render(scale=OCR_DPI / 72).to_pil()   # PDF units are 1/72 inch
    finally:
        pdf.close()
    with tempfile.TemporaryDirectory() as tmp:
        png = Path(tmp) / "page.png"
        image.save(png)
        return ocr_image(png)


def pdf_pages_with_ocr(path: Path, ocr: bool = True,
                       max_pages: int | None = None) -> tuple[list[str], list[int]]:
    """(text of each page, 0-based indices of pages whose text came from OCR).

    Step 1: pypdf reads the text objects stored in the PDF (exact, fast).
    Step 2: pages with almost no stored text are probably images of text (some Take-Two decks
    were exported that way); those pages are rendered and read with Tesseract OCR, if it is
    installed. OCR text can contain reading errors, so those pages are listed in the metadata.
    The OCR text is used only if it is longer than what the text layer gave.
    """
    import logging

    from pypdf import PdfReader  # imported here so HTML/TXT imports work without pypdf

    # pypdf logs harmless repairs of slightly broken PDFs ("Ignoring wrong pointing object").
    logging.getLogger("pypdf").setLevel(logging.ERROR)
    reader = PdfReader(str(path))
    selected = reader.pages if max_pages is None else reader.pages[:max_pages]
    pages = [normalize_text(page.extract_text() or "") for page in selected]
    ocr_used: list[int] = []
    if ocr and tesseract_version():
        for i, text in enumerate(pages):
            if len(text) < OCR_MIN_CHARS:
                ocr_text = normalize_text(ocr_pdf_page(path, i))
                if len(ocr_text) > len(text):
                    pages[i] = ocr_text
                    ocr_used.append(i)
    return pages, ocr_used


def pdf_pages(path: Path, ocr: bool = True, max_pages: int | None = None) -> list[str]:
    """Text of each PDF page (with OCR for image-only pages when Tesseract is installed)."""
    return pdf_pages_with_ocr(path, ocr, max_pages)[0]


def join_pages(pages: list[str]) -> tuple[str, list[int]]:
    """Join page texts and remember where each page starts (character offset).

    The offsets let a later evidence view say "page 7" for a quoted sentence.
    Pages are already normalised, so normalising the joined text again does not move them.
    Empty pages are left out of the text (offset None): joining them would create runs of
    blank lines that normalisation collapses, which would shift every later offset.
    """
    starts: list[int | None] = []
    parts: list[str] = []
    pos = 0
    for p in pages:
        if not p:
            starts.append(None)
            continue
        starts.append(pos)
        parts.append(p)
        pos += len(p) + len(PAGE_SEP)
    return PAGE_SEP.join(parts), starts


def extract_text(path: Path) -> tuple[str, dict]:
    """(text, extra meta) for one supported file."""
    kind = SUPPORTED[path.suffix.lower()]
    if kind == "pdf":
        pages, ocr_used = pdf_pages_with_ocr(path)
        text, starts = join_pages(pages)
        empty = sum(1 for p in pages if not p)
        meta = {"format": "pdf", "n_pages": len(pages), "page_starts": starts,
                "empty_pages": empty, "ocr_pages": [i + 1 for i in ocr_used]}   # 1-based
        if ocr_used:
            meta["ocr_engine"] = f"{tesseract_version()} (eng, psm 3, {OCR_DPI} dpi)"
        return text, meta
    raw = path.read_text(encoding="utf-8", errors="replace")
    if kind == "html":
        return html_to_text(raw), {"format": "html"}
    return normalize_text(raw), {"format": "text"}


def file_sha256(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


# ------------------------------------------------------------------ metadata sheet

def read_sources_csv(path: Path) -> dict[str, dict]:
    """file name -> row. Missing sheet = no metadata yet."""
    if not path.exists():
        return {}
    with path.open(encoding="utf-8", newline="") as f:
        return {row["file"].strip(): {k: (v or "").strip() for k, v in row.items()}
                for row in csv.DictReader(f) if row.get("file")}


def check_row(row: dict) -> list[str]:
    """Problems with one metadata row (empty list = fine)."""
    problems = []
    for key in ("url", "publisher", "published"):
        if not row.get(key):
            problems.append(f"missing {key}")
    if row.get("published") and not _ISO_DATE.match(row["published"]):
        problems.append(f"published must be YYYY-MM-DD, got {row['published']!r}")
    return problems


def write_template(inbox: Path, csv_path: Path) -> list[str]:
    """Append an empty row for every supported inbox file not yet in the sheet."""
    known = read_sources_csv(csv_path)
    new = [p.name for p in sorted(inbox.iterdir())
           if p.is_file() and p.suffix.lower() in SUPPORTED and p.name not in known]
    if new:
        exists = csv_path.exists()
        with csv_path.open("a", encoding="utf-8", newline="") as f:
            w = csv.DictWriter(f, fieldnames=CSV_FIELDS)
            if not exists:
                w.writeheader()
            for name in new:
                w.writerow({"file": name})
    return new


# ------------------------------------------------------------------ import

def import_file(path: Path, row: dict, store: JsonlStore, files_dir: Path) -> tuple[str, str]:
    """Import one file. Returns (status, message); status is added / skipped / warning / error."""
    try:
        text, extra = extract_text(path)
    except Exception as e:  # a broken file must not stop the whole import
        return "error", f"could not read: {e}"
    if not text:
        return "error", "no text extracted (scanned PDF? needs OCR)"

    digest = file_sha256(path)
    # Keep an untouched copy of the original file, named by its hash (never overwritten).
    files_dir.mkdir(parents=True, exist_ok=True)
    stored = files_dir / f"{digest[:16]}{path.suffix.lower()}"
    if not stored.exists():
        shutil.copy2(path, stored)

    problems = check_row(row)
    doc = ProvenanceDoc(
        source_type=row.get("source_type") or "manual_upload",
        publisher=row.get("publisher", ""),
        # Without a URL the file hash is the identity, so the same file is never imported twice.
        url=row.get("url") or f"inbox://{digest}",
        title=row.get("title") or path.stem,
        published=row.get("published", ""),
        license_note=row.get("license_note") or DEFAULT_LICENSE,
        text=text,
        meta={**extra, "original_name": path.name, "file_sha256": digest,
              "stored_file": stored.name, "notes": row.get("notes", ""),
              "metadata_problems": problems},
    )
    if not store.add(doc):
        return "skipped", "already imported (same URL or same text)"
    if problems:
        return "warning", "imported, but " + "; ".join(problems)
    if extra.get("empty_pages"):
        return "warning", f"imported, but {extra['empty_pages']} of {extra['n_pages']} pages had no text"
    if extra.get("ocr_pages"):
        return "warning", (f"imported; {len(extra['ocr_pages'])} of {extra['n_pages']} pages read by OCR "
                           f"(may contain reading errors)")
    return "added", f"{len(text):,} chars"


def import_inbox(inbox: Path, out_dir: Path, csv_path: Path | None = None) -> dict:
    csv_path = csv_path or inbox / "sources.csv"
    meta = read_sources_csv(csv_path)
    store = JsonlStore(out_dir / "docs.jsonl")
    stats = {"added": 0, "warning": 0, "skipped": 0, "error": 0, "unsupported": []}
    for path in sorted(inbox.iterdir()):
        if not path.is_file() or path.name == csv_path.name or path.name.startswith("."):
            continue
        if path.suffix.lower() not in SUPPORTED:
            stats["unsupported"].append(path.name)
            continue
        status, msg = import_file(path, meta.get(path.name, {}), store, out_dir / "files")
        stats[status] += 1
        print(f"  [{status:<7}] {path.name}: {msg}")
    return stats


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--inbox", default="data/inbox")
    ap.add_argument("--out", default="data/raw/inbox")
    ap.add_argument("--template", action="store_true",
                    help="only add rows for new files to sources.csv, import nothing")
    a = ap.parse_args()
    inbox = Path(a.inbox)
    inbox.mkdir(parents=True, exist_ok=True)
    if a.template:
        new = write_template(inbox, inbox / "sources.csv")
        print(f"added {len(new)} row(s) to {inbox / 'sources.csv'}: {new}")
        return
    stats = import_inbox(inbox, Path(a.out))
    print(json.dumps(stats, indent=2))


if __name__ == "__main__":
    main()
