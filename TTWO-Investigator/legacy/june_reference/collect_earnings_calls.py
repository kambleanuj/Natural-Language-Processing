"""
collect_earnings_calls.py
Source 4 (Bonus): Take-Two earnings call transcripts from The Motley Fool.
Fix: extract from whole page (the <article> tag was near-empty, returning
only ~83 chars), then trim nav/footer to the transcript section.
"""

import requests
import hashlib
import json
import re
import time
from datetime import datetime, timezone
from pathlib import Path
from bs4 import BeautifulSoup

HEADERS = {
    "User-Agent": "Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36 "
                  "(KHTML, like Gecko) Chrome/124.0.0.0 Safari/537.36",
    "Accept-Language": "en-US,en;q=0.9",
}

TRANSCRIPT_URLS = [
    "https://www.fool.com/earnings/call-transcripts/2026/05/21/take-two-ttwo-q4-2026-earnings-transcript/",
    "https://www.fool.com/earnings/call-transcripts/2026/02/03/take-two-ttwo-q3-2026-earnings-call-transcript/",
    "https://www.fool.com/earnings/call-transcripts/2025/11/27/take-two-ttwo-q2-2026-earnings-call-transcript/",
    "https://www.fool.com/earnings/call-transcripts/2025/08/07/take-two-ttwo-q1-2026-earnings-call-transcript/",
    "https://www.fool.com/earnings/call-transcripts/2025/02/07/take-two-interactive-software-ttwo-q3-2025-earning/",
    "https://www.fool.com/earnings/call-transcripts/2024/11/06/take-two-interactive-software-ttwo-q2-2025-earning/",
    "https://www.fool.com/earnings/call-transcripts/2024/08/08/take-two-interactive-software-ttwo-q1-2025-earning/",
    "https://www.fool.com/earnings/call-transcripts/2024/05/16/take-two-interactive-software-ttwo-q4-2024-earning/",
    "https://www.fool.com/earnings/call-transcripts/2024/02/08/take-two-interactive-software-ttwo-q3-2024-earning/",
    "https://www.fool.com/earnings/call-transcripts/2023/11/08/take-two-interactive-software-ttwo-q2-2024-earning/",
]


def make_id(text: str) -> str:
    return hashlib.md5(text.encode()).hexdigest()[:12]


def clean_text(text: str) -> str:
    return re.sub(r"\s+", " ", text).strip()


def parse_quarter_from_url(url: str) -> str:
    match = re.search(r"q(\d)[-\s]?(20\d\d)", url, re.IGNORECASE)
    if match:
        return f"Q{match.group(1)} FY{match.group(2)}"
    return "Unknown quarter"


def parse_date_from_url(url: str) -> str:
    match = re.search(r"/(\d{4})/(\d{2})/(\d{2})/", url)
    if match:
        return f"{match.group(1)}-{match.group(2)}-{match.group(3)}"
    return ""


def trim_to_transcript(full_page_text: str) -> str:
    text = full_page_text
    start_markers = ["Prepared Remarks", "Operator", "Good afternoon"]
    start_idx = len(text)
    for marker in start_markers:
        i = text.find(marker)
        if i != -1:
            start_idx = min(start_idx, i)
    if start_idx == len(text):
        start_idx = 0

    end_markers = [
        "This article is a transcript",
        "All earnings call transcripts",
        "Read Next",
        "Premium Investing Services",
    ]
    end_idx = len(text)
    for marker in end_markers:
        i = text.find(marker, start_idx)
        if i != -1:
            end_idx = min(end_idx, i)

    return text[start_idx:end_idx].strip()


def fetch_transcript(url: str) -> dict:
    try:
        resp = requests.get(url, headers=HEADERS, timeout=20)
    except Exception as e:
        print(f"    REQUEST ERROR: {e}")
        return {"full_text": "", "takeaways": ""}

    if resp.status_code != 200:
        print(f"    failed to fetch ({resp.status_code})")
        return {"full_text": "", "takeaways": ""}

    soup = BeautifulSoup(resp.text, "html.parser")
    for tag in soup(["script", "style", "noscript"]):
        tag.decompose()

    whole_page_text = clean_text(soup.get_text(separator=" "))
    full_text = trim_to_transcript(whole_page_text)
    print(f"    raw page: {len(whole_page_text)} chars -> trimmed transcript: {len(full_text)} chars")

    takeaways = ""
    m = re.search(r"TAKEAWAYS(.*?)(SUMMARY|INDUSTRY GLOSSARY|Full Conference Call)", whole_page_text, re.DOTALL)
    if m:
        takeaways = clean_text(m.group(1))

    return {"full_text": full_text, "takeaways": takeaways}


def collect():
    docs = {}
    for url in TRANSCRIPT_URLS:
        quarter = parse_quarter_from_url(url)
        print(f"  [{quarter}] fetching transcript...")
        result = fetch_transcript(url)
        time.sleep(1)
        full_text = result["full_text"]
        if not full_text or len(full_text) < 1000:
            print("    skipped (could not fetch usable content)")
            continue
        call_date = parse_date_from_url(url)
        doc_id = make_id(url)
        docs[doc_id] = {
            "id": doc_id, "source": "earnings_call", "source_type": "company_official",
            "outlet": "The Motley Fool (transcript)",
            "title": f"Take-Two Interactive {quarter} Earnings Call Transcript",
            "text": full_text[:20000], "url": url, "published": call_date,
            "quarter": quarter, "query": "earnings_call",
            "collected_at": datetime.now(timezone.utc).isoformat(),
        }
        print(f"    SAVED transcript ({len(full_text)} chars)")
        if result["takeaways"] and len(result["takeaways"]) > 100:
            takeaway_id = make_id(url + "_takeaways")
            docs[takeaway_id] = {
                "id": takeaway_id, "source": "earnings_call", "source_type": "company_official",
                "outlet": "The Motley Fool (takeaways summary)",
                "title": f"Take-Two Interactive {quarter} Key Takeaways",
                "text": result["takeaways"][:4000], "url": url, "published": call_date,
                "quarter": quarter, "query": "earnings_call_takeaways",
                "collected_at": datetime.now(timezone.utc).isoformat(),
            }
            print("    SAVED takeaways summary")
    return list(docs.values())


if __name__ == "__main__":
    Path("data").mkdir(exist_ok=True)
    documents = collect()
    out = Path("data/earnings_calls_raw.json")
    out.write_text(json.dumps(documents, indent=2, ensure_ascii=False))
    print(f"\nSaved {len(documents)} earnings call documents -> {out}")
