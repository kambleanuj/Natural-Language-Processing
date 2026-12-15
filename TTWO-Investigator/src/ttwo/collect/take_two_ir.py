"""Stage Take-Two IR PDFs that Anuj saved by hand: identify, rename, fill metadata.

Downloaded IR files have inconsistent names ("CALL NOTES Q1 FISCAL 2027", "Investor Presentation
SUMMER 2026", "1Q FY27 FINAL"), so files are identified by the TEXT on their first page, not by
their name. The URL and call date come from `configs/sources/take_two_ir_links.csv` (the links
listed on take2games.com/ir/quarterly-earnings, read on 2026-12-10).

Nothing here touches the network. Originals are copied, never moved or changed.

Usage:
  python -m ttwo.collect.take_two_ir ~/Desktop/*.pdf ~/Downloads/*.pdf
  python -m ttwo.collect.inbox          # then import as usual
"""
from __future__ import annotations

import argparse
import csv
import re
import shutil
from pathlib import Path

from .inbox import CSV_FIELDS, file_sha256, pdf_pages, read_sources_csv

LINKS_CSV = Path("configs/sources/take_two_ir_links.csv")
ORDINAL = {"first": 1, "second": 2, "third": 3, "fourth": 4}
MONTHS = ("JANUARY|FEBRUARY|MARCH|APRIL|MAY|JUNE|JULY|AUGUST|SEPTEMBER|OCTOBER|NOVEMBER|DECEMBER")
SOURCE_TYPE = {
    "earnings_presentation": "company_earnings_presentation",
    "investor_presentation": "company_investor_presentation",
    "prepared_remarks": "company_prepared_remarks",
    "earnings_release": "company_earnings_release",
}
FILE_LABEL = {
    "earnings_presentation": "Earnings Presentation",
    "investor_presentation": "Investor Presentation",
    "prepared_remarks": "Prepared Remarks",
    "earnings_release": "Earnings Release",
}

# Patterns written from the real first pages of the Q1/Q2 FY2027 files (2026-12-10).
# Q4 files may say "fourth quarter and fiscal year"; the ".{0,60}?" gap allows that wording.
_REMARKS = re.compile(r"results\s+for\s+(?:the\s+)?(first|second|third|fourth)\s+quarter.{0,60}?fiscal\s+year\s+(\d{4})",
                      re.I | re.S)
# OCR of the Q4 FY25 deck puts another phrase between the year and "RESULTS", hence ".{0,40}?".
_DECK = re.compile(r"(first|second|third|fourth)\s+quarter.{0,40}?fiscal(?:\s+year)?\s+(\d{4}).{0,40}?results",
                   re.I | re.S)
# Real Q1 FY27 release title: "Reports Results for Fiscal First Quarter 2027" ("Fiscal" first).
_RELEASE = re.compile(r"reports\s+results\s+for\s+(?:the\s+)?(?:fiscal\s+)?(first|second|third|fourth)\s+quarter"
                      r".{0,40}?(\d{4})",
                      re.I | re.S)
_INVESTOR = re.compile(rf"\b({MONTHS})\s+(\d{{4}})\b", re.I)


def identify(first_pages: str) -> tuple[str, str] | None:
    """(key, kind) from the text of the first pages, or None if unknown.

    key is a quarter like "Q1 FY2027" (for decks, remarks, releases) or a month like
    "AUGUST 2026" (for investor presentations, which are titled by month, not quarter).
    Order matters: a release also mentions "quarter", so the most specific checks come first.
    """
    head = first_pages[:3000]
    # Call scripts open with "SAFE HARBOR" (Q1/Q2 FY27, Q4 FY26) or "... Conference Call" (Q3 FY26).
    if re.search(r"safe harbor|conference call", head, re.I) and (m := _REMARKS.search(head)):
        return f"Q{ORDINAL[m.group(1).lower()]} FY{m.group(2)}", "prepared_remarks"
    if re.search(r"exhibit 99\.1|for immediate release", head, re.I) and (m := _RELEASE.search(head)):
        return f"Q{ORDINAL[m.group(1).lower()]} FY{m.group(2)}", "earnings_release"
    if m := _DECK.search(head):
        return f"Q{ORDINAL[m.group(1).lower()]} FY{m.group(2)}", "earnings_presentation"
    first = head[:300]   # investor decks: a short title page with only company name and month
    if "NASDAQ: TTWO" in first.upper() and "QUARTER" not in first.upper() and (m := _INVESTOR.search(first)):
        return f"{m.group(1).upper()} {m.group(2)}", "investor_presentation"
    return None


def load_links(path: Path = LINKS_CSV) -> list[dict]:
    with path.open(encoding="utf-8", newline="") as f:
        return list(csv.DictReader(f))


def find_link(key: str, kind: str, links: list[dict]) -> dict | None:
    for row in links:
        if row["kind"] != kind:
            continue
        if kind == "investor_presentation":
            if row["title"].upper().endswith(key):          # "Investor Presentation - August 2026"
                return row
        elif row["quarter"] == key:
            return row
    return None


def short_quarter(q: str) -> str:
    """'Q1 FY2027' -> 'Q1 FY27' for file names."""
    return re.sub(r"FY20(\d\d)", r"FY\1", q)


def stage(paths: list[Path], inbox: Path, links: list[dict]) -> dict:
    """Copy identified PDFs into the inbox under a clean name and fill sources.csv."""
    inbox.mkdir(parents=True, exist_ok=True)
    csv_path = inbox / "sources.csv"
    rows = read_sources_csv(csv_path)
    stats = {"staged": [], "already_there": [], "conflict": [], "unknown": [], "no_link": [], "error": []}
    for p in paths:
        try:
            pages = pdf_pages(p, max_pages=2)     # identification only needs the first pages
        except Exception as e:                    # e.g. file moved or broken: report, go on
            stats["error"].append(f"{p.name}: {type(e).__name__}: {e}")
            continue
        found = identify("\n".join(pages[:2]))
        if not found:
            stats["unknown"].append(p.name)
            continue
        key, kind = found
        link = find_link(key, kind, links)
        if not link:
            stats["no_link"].append(f"{p.name} ({key}, {kind})")
            continue
        name = f"{short_quarter(link['quarter'])} {FILE_LABEL[kind]}.pdf"
        target = inbox / name
        if target.exists() and file_sha256(target) != file_sha256(p):
            # Same name, different content: probably a wrong identification. Touch nothing.
            stats["conflict"].append(f"{p.name} looks like {name}, but a different file has that name")
            continue
        if target.exists():
            stats["already_there"].append(name)
        else:
            shutil.copy2(p, target)
            stats["staged"].append(f"{p.name} -> {name}")
        rows[name] = {**rows.get(name, {}), "file": name, "url": link["url"],
                      "publisher": "Take-Two Interactive (Investor Relations)",
                      "published": link["call_date"], "title": link["title"],
                      "source_type": SOURCE_TYPE[kind],
                      "notes": (f"saved manually by Anuj from take2games.com/ir/quarterly-earnings; "
                                f"downloaded file name: {p.name}"
                                + ("; same content as the SEC 8-K EX-99.1 (near-duplicate test case)"
                                   if kind == "earnings_release" else ""))}
    with csv_path.open("w", encoding="utf-8", newline="") as f:
        w = csv.DictWriter(f, fieldnames=CSV_FIELDS)
        w.writeheader()
        for row in rows.values():
            w.writerow({k: row.get(k, "") for k in CSV_FIELDS})
    return stats


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("files", nargs="+", type=Path)
    ap.add_argument("--inbox", default="data/inbox", type=Path)
    a = ap.parse_args()
    pdfs = [p for p in a.files if p.suffix.lower() == ".pdf" and p.is_file()]
    stats = stage(pdfs, a.inbox, load_links())
    for k, v in stats.items():
        print(f"{k} ({len(v)}):")
        for item in v:
            print("   ", item)


if __name__ == "__main__":
    main()
