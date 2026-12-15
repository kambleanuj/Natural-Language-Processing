"""Shared collector utilities: provenance records, polite HTTP, incremental JSONL store.

Design rules (see docs/SOURCES.md):
  * every document carries provenance (url, fetch time, content hash, license note)
  * the store is incremental: re-running a collector only adds documents it has not seen
  * raw text is stored as fetched (after HTML->text); cleaning happens in a later step
"""
from __future__ import annotations

import hashlib
import json
import os
import re
import time
import warnings
from dataclasses import asdict, dataclass, field
from datetime import datetime, timezone
from pathlib import Path

import requests
from bs4 import BeautifulSoup, XMLParsedAsHTMLWarning


# ---------------------------------------------------------------- provenance

@dataclass
class ProvenanceDoc:
    source_type: str          # e.g. "sec_filing"
    publisher: str            # e.g. "SEC EDGAR"
    url: str
    title: str
    published: str            # ISO date, "" if unknown
    license_note: str
    text: str
    meta: dict = field(default_factory=dict)
    fetched_at: str = field(default_factory=lambda: datetime.now(timezone.utc).isoformat(timespec="seconds"))
    doc_id: str = ""
    content_sha256: str = ""

    def __post_init__(self) -> None:
        self.text = normalize_text(self.text)
        self.doc_id = self.doc_id or make_doc_id(self.source_type, self.url)
        self.content_sha256 = sha256_text(self.text)

    def to_json(self) -> str:
        return json.dumps(asdict(self), ensure_ascii=False)


def normalize_text(s: str) -> str:
    """Collapse runs of spaces/tabs, keep paragraph breaks, strip ends."""
    s = s.replace(" ", " ")
    s = re.sub(r"[ \t\r\f\v]+", " ", s)
    s = re.sub(r"\n\s*\n+", "\n\n", s)
    s = re.sub(r" ?\n ?", "\n", s)
    return s.strip()


def sha256_text(s: str) -> str:
    return hashlib.sha256(s.encode("utf-8")).hexdigest()


def make_doc_id(source_type: str, url: str) -> str:
    return sha256_text(f"{source_type}|{url}")[:16]


# ---------------------------------------------------------------- incremental store

class JsonlStore:
    """Append-only JSONL file with in-memory index of doc_ids and content hashes.

    `add` returns True if the document was new, False if it was skipped as an exact
    duplicate (same doc_id or same content hash). Near-duplicate detection is a later
    pipeline stage; this is only the exact-match safety net.
    """

    def __init__(self, path: Path):
        self.path = Path(path)
        self.path.parent.mkdir(parents=True, exist_ok=True)
        self.ids: set[str] = set()
        self.hashes: set[str] = set()
        if self.path.exists():
            with self.path.open(encoding="utf-8") as f:
                for line in f:
                    line = line.strip()
                    if not line:
                        continue
                    d = json.loads(line)
                    self.ids.add(d["doc_id"])
                    self.hashes.add(d["content_sha256"])

    def add(self, doc: ProvenanceDoc) -> bool:
        if doc.doc_id in self.ids or doc.content_sha256 in self.hashes:
            return False
        with self.path.open("a", encoding="utf-8") as f:
            f.write(doc.to_json() + "\n")
        self.ids.add(doc.doc_id)
        self.hashes.add(doc.content_sha256)
        return True


# ---------------------------------------------------------------- polite HTTP

def get_user_agent() -> str:
    """SEC fair-access policy requires a declared User-Agent with a contact address."""
    ua = os.environ.get("TTWO_USER_AGENT", "").strip()
    if not ua:
        # Fallback: read a local, git-ignored .env file (KEY="value" lines) in the project root.
        env_file = Path(".env")
        if env_file.exists():
            for line in env_file.read_text(encoding="utf-8").splitlines():
                key, sep, value = line.partition("=")
                if sep and key.strip() == "TTWO_USER_AGENT":
                    ua = value.strip().strip('"').strip("'")
    if not ua or "@" not in ua:
        raise RuntimeError(
            'Set TTWO_USER_AGENT to your name and real email, e.g. '
            'export TTWO_USER_AGENT="Your Name your.email@example.com"'
        )
    return ua


class PoliteSession:
    """requests.Session with a minimum interval between calls and simple retry/backoff.

    Default interval 0.2 s (about 5 requests/second), well under the SEC limit of 10/s.
    """

    def __init__(self, user_agent: str, min_interval: float = 0.2, retries: int = 4):
        self.s = requests.Session()
        self.s.headers.update({"User-Agent": user_agent, "Accept-Encoding": "gzip, deflate"})
        self.min_interval = min_interval
        self.retries = retries
        self._last = 0.0

    def get(self, url: str, **kw) -> requests.Response:
        last_err: Exception | None = None
        timeout = kw.pop("timeout", 30)
        for attempt in range(self.retries + 1):
            wait = self.min_interval - (time.monotonic() - self._last)
            if wait > 0:
                time.sleep(wait)
            self._last = time.monotonic()
            try:
                r = self.s.get(url, timeout=timeout, **kw)
            except requests.RequestException as e:  # network error: back off and retry
                last_err = e
                time.sleep(2 ** attempt)
                continue
            if r.status_code in (429, 500, 502, 503, 504):
                time.sleep(2 ** attempt)
                last_err = RuntimeError(f"HTTP {r.status_code} for {url}")
                continue
            r.raise_for_status()
            return r
        raise RuntimeError(f"giving up on {url}: {last_err}")


# ---------------------------------------------------------------- HTML -> text

def html_to_text(html: str) -> str:
    """Convert (i)XBRL / plain HTML to readable text.

    Removes script/style and the hidden `ix:header` block that inline-XBRL filings put at
    the top of the body (machine facts, not prose).
    """
    # iXBRL filings start with "<?xml ...?>", so bs4 warns "XML parsed as HTML". The HTML
    # parser is deliberate: it keeps "ix:header" as a plain tag name we can delete.
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", XMLParsedAsHTMLWarning)
        soup = BeautifulSoup(html, "lxml")
    for tag in soup.find_all(["script", "style", "ix:header"]):
        tag.decompose()
    for br in soup.find_all("br"):
        br.replace_with("\n")
    for blk in soup.find_all(["p", "div", "tr", "li", "h1", "h2", "h3", "h4", "table"]):
        blk.append("\n")
    return normalize_text(soup.get_text(" "))
