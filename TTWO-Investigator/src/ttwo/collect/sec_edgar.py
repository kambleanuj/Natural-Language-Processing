"""SEC EDGAR collector for Take-Two Interactive (CIK 0000946581).

Collects 10-K / 10-Q / 8-K primary documents (and 8-K press-release exhibits) plus the
structured XBRL "company facts" JSON.

Facts used here were checked against SEC documentation:
  * submissions: https://data.sec.gov/submissions/CIK##########.json (10-digit CIK)
  * a declared User-Agent is required; fair-access limit is 10 requests/second
  * filing documents live under https://www.sec.gov/Archives/edgar/data/<cik>/<accession-no-dashes>/<file>

Run:
  export TTWO_USER_AGENT="Your Name your.email@example.com"
  python -m ttwo.collect.sec_edgar --since 2024-04-01 --forms 10-K 10-Q 8-K
"""
from __future__ import annotations

import argparse
import json
import re
from datetime import datetime, timezone
from pathlib import Path

from bs4 import BeautifulSoup

from .common import JsonlStore, PoliteSession, ProvenanceDoc, get_user_agent, html_to_text

CIK = "0000946581"
CIK_INT = int(CIK)
SUBMISSIONS_URL = f"https://data.sec.gov/submissions/CIK{CIK}.json"
SUBMISSIONS_EXTRA_URL = "https://data.sec.gov/submissions/{name}"
COMPANYFACTS_URL = f"https://data.sec.gov/api/xbrl/companyfacts/CIK{CIK}.json"
ARCHIVE_BASE = f"https://www.sec.gov/Archives/edgar/data/{CIK_INT}"
LICENSE_NOTE = "US federal public filing (SEC EDGAR); collected under SEC fair-access policy"

_EX99_NAME = re.compile(r"(ex[-_]?99|exhibit[-_]?99)", re.IGNORECASE)


# ------------------------------------------------------------------ pure parsing (tested offline)

def rows_from_arrays(arrays: dict) -> list[dict]:
    """Turn EDGAR's parallel arrays (accessionNumber[], form[], ...) into row dicts."""
    keys = ["accessionNumber", "filingDate", "reportDate", "form", "primaryDocument"]
    n = len(arrays.get("accessionNumber", []))
    rows = []
    for i in range(n):
        row = {k: (arrays.get(k) or [""] * n)[i] for k in keys}
        rows.append(row)
    return rows


def select_filings(rows: list[dict], forms: set[str], since: str) -> list[dict]:
    """Keep wanted form types filed on/after `since` (ISO date string comparison is valid)."""
    out = [
        r for r in rows
        if r["form"] in forms and r["filingDate"] >= since and r["primaryDocument"]
    ]
    out.sort(key=lambda r: r["filingDate"])
    return out


def filing_dir_url(accession: str) -> str:
    return f"{ARCHIVE_BASE}/{accession.replace('-', '')}"


def primary_doc_url(row: dict) -> str:
    return f"{filing_dir_url(row['accessionNumber'])}/{row['primaryDocument']}"


def pick_ex99(index_json: dict) -> list[str]:
    """Names of press-release style exhibits (EX-99.x) from a filing's index.json.

    Heuristic on file names (EDGAR names vary by filing agent); logged, not guaranteed.
    """
    items = index_json.get("directory", {}).get("item", [])
    names = [it.get("name", "") for it in items]
    return [n for n in names if _EX99_NAME.search(n) and n.lower().endswith((".htm", ".html"))]


# Which exhibits to keep, per form type, by their OFFICIAL EDGAR type:
#   EX-99.x = press releases (e.g. quarterly earnings release attached to an 8-K)
#   EX-21.x = list of subsidiaries (attached to the 10-K; source of our entity list)
WANTED_EXHIBITS = {"8-K": ("EX-99",), "10-K": ("EX-21",), "10-Q": ()}


def exhibits_from_index_html(index_html: str, wanted_prefixes: tuple[str, ...]) -> list[tuple[str, str]]:
    """(file name, type) of wanted exhibits, read from a filing's "-index.html" page.

    Why not file names: the 2024-05-16 earnings release is called "ttwo4q24earningsrelease.htm",
    which a name pattern like "ex99" misses. The index table's "Type" column is the filer's
    official exhibit type, so it does not depend on how a filing agent names files.
    Only the "Document Format Files" table is read (the other table holds XBRL data files).
    """
    if not wanted_prefixes:
        return []
    soup = BeautifulSoup(index_html, "lxml")
    table = soup.find("table", attrs={"summary": "Document Format Files"})
    out = []
    for tr in table.find_all("tr") if table else []:
        cells = tr.find_all("td")
        if len(cells) < 4 or not cells[2].find("a"):
            continue
        name = cells[2].find("a").get_text(strip=True)
        doc_type = cells[3].get_text(strip=True).upper()
        if doc_type.startswith(wanted_prefixes) and name.lower().endswith((".htm", ".html")):
            out.append((name, doc_type))
    return out


# ------------------------------------------------------------------ collection (network)

def list_filings(session: PoliteSession, forms: set[str], since: str) -> list[dict]:
    main = session.get(SUBMISSIONS_URL).json()
    rows = rows_from_arrays(main["filings"]["recent"])
    # Older filings sit in extra JSON files; fetch those that overlap the window.
    for extra in main["filings"].get("files", []):
        if extra.get("filingTo", "9999") >= since:
            js = session.get(SUBMISSIONS_EXTRA_URL.format(name=extra["name"])).json()
            rows += rows_from_arrays(js)
    # de-duplicate by accession number
    seen, uniq = set(), []
    for r in rows:
        if r["accessionNumber"] not in seen:
            seen.add(r["accessionNumber"])
            uniq.append(r)
    return select_filings(uniq, forms, since)


def collect(since: str, forms: set[str], out_dir: Path, max_filings: int | None = None) -> dict:
    session = PoliteSession(get_user_agent())
    store = JsonlStore(out_dir / "docs.jsonl")
    filings = list_filings(session, forms, since)
    if max_filings:
        filings = filings[:max_filings]
    stats = {"filings_listed": len(filings), "added": 0, "skipped_existing": 0, "errors": 0}

    for row in filings:
        targets = [(primary_doc_url(row), "primary")]
        wanted = WANTED_EXHIBITS.get(row["form"], ())
        if wanted:
            acc = row["accessionNumber"]
            try:
                idx_html = session.get(f"{filing_dir_url(acc)}/{acc}-index.html").text
                for name, doc_type in exhibits_from_index_html(idx_html, wanted):
                    targets.append((f"{filing_dir_url(acc)}/{name}", doc_type.lower()))
            except Exception as e:  # the primary doc is still fetched; the gap is logged
                stats["errors"] += 1
                print(f"  error: exhibit index for {acc}: {e}")
        for url, role in targets:
            try:
                html = session.get(url).text
                doc = ProvenanceDoc(
                    source_type="sec_filing",
                    publisher="SEC EDGAR (Take-Two Interactive)",
                    url=url,
                    title=f"{row['form']} {row['filingDate']} ({role})",
                    published=row["filingDate"],
                    license_note=LICENSE_NOTE,
                    text=html_to_text(html),
                    meta={
                        "form": row["form"], "accession": row["accessionNumber"],
                        "period": row["reportDate"], "role": role,
                    },
                )
                if store.add(doc):
                    stats["added"] += 1
                else:
                    stats["skipped_existing"] += 1
            except Exception as e:
                stats["errors"] += 1
                print(f"  error: {url}: {e}")
    # structured numbers for later claim checking
    # Raw data is never overwritten: one dated file per day; an existing file is kept as is.
    day = datetime.now(timezone.utc).strftime("%Y-%m-%d")
    facts_path = out_dir / f"companyfacts_{day}.json"
    if facts_path.exists():
        print(f"  note: {facts_path.name} already exists; kept unchanged")
    else:
        facts_path.write_text(session.get(COMPANYFACTS_URL).text, encoding="utf-8")
    return stats


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--since", default="2024-04-01", help="earliest filing date (YYYY-MM-DD)")
    ap.add_argument("--forms", nargs="+", default=["10-K", "10-Q", "8-K"])
    ap.add_argument("--out", default="data/raw/sec")
    ap.add_argument("--max-filings", type=int, default=None, help="limit for a trial run")
    a = ap.parse_args()
    stats = collect(a.since, set(a.forms), Path(a.out), a.max_filings)
    print(json.dumps(stats, indent=2))


if __name__ == "__main__":
    main()
