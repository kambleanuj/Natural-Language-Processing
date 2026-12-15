"""Polite downloader for news articles that Anuj picked by hand.

What it does, per link in configs/sources/news_links.csv:
  1. reads the site's robots.txt (once per site);
  2. FETCH only if robots.txt allows our declared user agent AND the site does not block
     the well-known AI crawlers (ClaudeBot, GPTBot, ...). A site that blocks AI crawlers is
     telling us it does not want AI use of its text, so we respect that even though our
     own user agent is a different name;
  3. otherwise the link goes on a "save by hand" list (data/raw/news/manual_save_list.csv).

What it never does: pretend to be a browser, retry after 401/403/429, get around
paywalls or consent walls, or send more than one request every few seconds.

Storage (append-only, nothing is overwritten):
  data/raw/news/html/<doc_id>.html   the page exactly as received (provenance)
  data/raw/news/docs.jsonl           extracted article text + metadata (ProvenanceDoc)
  data/raw/news/fetch_log.jsonl      one line per decision / request
"""
from __future__ import annotations

import argparse
import csv
import hashlib
import json
import sys
import time
from dataclasses import dataclass, field
from datetime import datetime, timezone
from pathlib import Path
from typing import Callable
from urllib.parse import urlparse
from urllib.robotparser import RobotFileParser

import requests

from .common import JsonlStore, ProvenanceDoc, make_doc_id

LINKS_CSV = Path("configs/sources/news_links.csv")
OUT_DIR = Path("data/raw/news")

# Honest identity. No personal e-mail here on purpose: news sites don't need it (unlike SEC).
UA_TOKEN = "ttwo-investigator-research"
USER_AGENT = f"{UA_TOKEN}/0.1 (non-commercial academic NLP research project; one request per article)"

# Crawlers that sites use to say "no AI use". If any of them is blocked for the article
# URL, we do not fetch it automatically.
AI_CRAWLERS = ("ClaudeBot", "anthropic-ai", "Claude-Web", "GPTBot", "CCBot", "Google-Extended")

MIN_INTERVAL_S = 5.0     # at least 5 seconds between any two requests
MIN_TEXT_CHARS = 800     # shorter "articles" are usually paywall / consent / error pages
LICENSE_NOTE = ("News article fetched once by a declared research script (robots.txt respected) "
                "for non-commercial academic research; text is not redistributed (URL list only)")

Getter = Callable[[str], "SimpleResponse"]


@dataclass
class SimpleResponse:
    status: int
    text: str
    url: str = ""


def requests_getter(timeout: int = 30) -> Getter:
    s = requests.Session()
    s.headers.update({"User-Agent": USER_AGENT})

    def get(url: str) -> SimpleResponse:
        r = s.get(url, timeout=timeout, allow_redirects=True)
        r.encoding = r.encoding or r.apparent_encoding
        return SimpleResponse(r.status_code, r.text, r.url)
    return get


# ---------------------------------------------------------------- robots.txt

@dataclass
class RobotsVerdict:
    fetch: bool
    reason: str
    crawl_delay: float = 0.0
    blocked_ai: list[str] = field(default_factory=list)


def robots_verdict(robots_txt: str | None, status: int, url: str) -> RobotsVerdict:
    """Decide from a robots.txt body (None if it could not be read) whether we may fetch."""
    if status == 404:          # no robots.txt at all: the standard says everything is allowed
        return RobotsVerdict(True, "no robots.txt (404)")
    if robots_txt is None or status >= 400:
        return RobotsVerdict(False, f"robots.txt unreadable (HTTP {status}); not guessing")
    rp = RobotFileParser()
    rp.parse(robots_txt.splitlines())
    if not rp.can_fetch(UA_TOKEN, url):
        return RobotsVerdict(False, "robots.txt disallows our research user agent")
    blocked = [bot for bot in AI_CRAWLERS if not rp.can_fetch(bot, url)]
    if blocked:
        return RobotsVerdict(False, "site blocks AI crawlers: " + ", ".join(blocked), blocked_ai=blocked)
    delay = rp.crawl_delay(UA_TOKEN) or 0
    return RobotsVerdict(True, "allowed by robots.txt", crawl_delay=float(delay))


# ---------------------------------------------------------------- extraction

def extract_article(html: str, url: str) -> tuple[str, dict]:
    """Main article text + page metadata, using trafilatura (boilerplate removal).

    trafilatura scores the page's text blocks (link density, length, tags such as
    <article>/<nav>) and keeps the main content; menus, ads and "related" boxes are dropped.
    Author names are deliberately NOT stored (personal data we don't need).
    """
    import trafilatura

    text = trafilatura.extract(html, url=url, output_format="txt", include_comments=False,
                               include_tables=True, favor_precision=True) or ""
    md = trafilatura.extract_metadata(html, default_url=url)
    meta = {
        "page_title": (md.title if md else "") or "",
        "page_date": (md.date if md else "") or "",
        "sitename": (md.sitename if md else "") or "",
    }
    return text, meta


# ---------------------------------------------------------------- the downloader

def read_links(path: Path) -> list[dict]:
    with path.open(newline="", encoding="utf-8") as f:
        return [{k: (v or "").strip() for k, v in row.items()} for row in csv.DictReader(f)]


class NewsFetcher:
    def __init__(self, out_dir: Path = OUT_DIR, get: Getter | None = None,
                 sleep: Callable[[float], None] = time.sleep, min_interval: float = MIN_INTERVAL_S):
        self.out = Path(out_dir)
        (self.out / "html").mkdir(parents=True, exist_ok=True)
        self.store = JsonlStore(self.out / "docs.jsonl")
        self.get = get or requests_getter()
        self.sleep = sleep
        self.min_interval = min_interval
        self._last = -1e9
        self._clock = time.monotonic
        self.robots: dict[str, RobotsVerdict | tuple] = {}
        self.stopped_hosts: set[str] = set()

    # one place that sends requests, so the delay can't be forgotten
    def _polite_get(self, url: str, delay: float = 0.0) -> SimpleResponse:
        wait = max(self.min_interval, delay) - (self._clock() - self._last)
        if wait > 0:
            self.sleep(wait)
        self._last = self._clock()
        return self.get(url)

    def _log(self, rec: dict) -> None:
        rec["at"] = datetime.now(timezone.utc).isoformat(timespec="seconds")
        with (self.out / "fetch_log.jsonl").open("a", encoding="utf-8") as f:
            f.write(json.dumps(rec, ensure_ascii=False) + "\n")

    def check(self, url: str) -> RobotsVerdict:
        p = urlparse(url)
        host = p.netloc.lower()
        if host.endswith("news.google.com"):
            return RobotsVerdict(False, "Google News redirect link: open it and copy the real article URL")
        if host not in self.robots:
            robots_url = f"{p.scheme}://{p.netloc}/robots.txt"
            try:
                r = self._polite_get(robots_url)
                body = r.text if r.status < 400 else None
                self.robots[host] = (body, r.status)
            except requests.RequestException as e:
                self.robots[host] = (None, 0)
                self._log({"url": robots_url, "status": "robots_error", "error": str(e)})
        body, status = self.robots[host]
        return robots_verdict(body, status, url)

    def process(self, row: dict, check_only: bool = False) -> dict:
        url = row["url"]
        host = urlparse(url).netloc.lower()
        doc_id = make_doc_id("news_article", url)
        res = {"event": row.get("event", ""), "outlet": row.get("outlet", ""), "url": url, "doc_id": doc_id}

        if row.get("saved_as"):
            return {**res, "status": "skipped", "reason": f"already saved by hand ({row['saved_as']})"}
        if doc_id in self.store.ids:
            return {**res, "status": "skipped", "reason": "already downloaded"}
        if host in self.stopped_hosts:
            return {**res, "status": "manual", "reason": "site rate-limited us earlier; not retrying"}

        v = self.check(url)
        if not v.fetch:
            out = {**res, "status": "manual", "reason": v.reason}
            self._log(out)
            return out
        if check_only:
            return {**res, "status": "would_fetch", "reason": v.reason}

        try:
            r = self._polite_get(url, v.crawl_delay)
        except requests.RequestException as e:
            out = {**res, "status": "error", "reason": f"network error: {e}"}
            self._log(out)
            return out
        if r.status == 429:
            self.stopped_hosts.add(host)
        if r.status >= 400:
            out = {**res, "status": "manual", "reason": f"HTTP {r.status}; not retrying"}
            self._log(out)
            return out

        raw_path = self.out / "html" / f"{doc_id}.html"
        if not raw_path.exists():              # never overwrite raw data
            raw_path.write_text(r.text, encoding="utf-8")
        html_sha = hashlib.sha256(r.text.encode("utf-8")).hexdigest()

        text, pmeta = extract_article(r.text, url)
        if len(text) < MIN_TEXT_CHARS:
            out = {**res, "status": "manual",
                   "reason": f"only {len(text)} chars of article text (paywall/consent page?)"}
            self._log({**out, "raw_html": str(raw_path)})
            return out

        problems = []
        if pmeta["page_date"] and row.get("published") and pmeta["page_date"][:10] != row["published"]:
            problems.append(f"page date {pmeta['page_date'][:10]} != listed {row['published']}")
        doc = ProvenanceDoc(
            source_type="news_article",
            publisher=row.get("outlet") or pmeta["sitename"],
            url=url,
            title=pmeta["page_title"] or row.get("title", ""),
            published=row.get("published", ""),
            license_note=LICENSE_NOTE,
            text=text,
            meta={"event": row.get("event", ""), "page_date": pmeta["page_date"],
                  "sitename": pmeta["sitename"], "final_url": r.url or url,
                  "raw_html": str(raw_path), "html_sha256": html_sha,
                  "extractor": "trafilatura " + _version("trafilatura"),
                  "robots": v.reason, "user_agent": USER_AGENT,
                  "notes": row.get("notes", ""), "metadata_problems": problems},
            doc_id=doc_id,
        )
        added = self.store.add(doc)
        out = {**res, "status": "added" if added else "skipped",
               "reason": "ok" if added else "same text already stored", "chars": len(doc.text),
               "problems": problems}
        self._log(out)
        return out


def _version(pkg: str) -> str:
    from importlib.metadata import version
    try:
        return version(pkg)
    except Exception:
        return "?"


def write_manual_list(results: list[dict], path: Path) -> int:
    rows = [r for r in results if r["status"] == "manual"]
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", newline="", encoding="utf-8") as f:   # derived file, rebuilt each run
        w = csv.DictWriter(f, fieldnames=["event", "outlet", "url", "reason"])
        w.writeheader()
        for r in rows:
            w.writerow({k: r.get(k, "") for k in ["event", "outlet", "url", "reason"]})
    return len(rows)


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--csv", type=Path, default=LINKS_CSV)
    ap.add_argument("--out", type=Path, default=OUT_DIR)
    ap.add_argument("--events", nargs="*", help="only these events, e.g. E9 E12")
    ap.add_argument("--check-only", action="store_true", help="read robots.txt only, fetch no articles")
    a = ap.parse_args(argv)

    rows = read_links(a.csv)
    if a.events:
        rows = [r for r in rows if r.get("event") in set(a.events)]
    f = NewsFetcher(a.out)
    results = []
    for row in rows:
        res = f.process(row, check_only=a.check_only)
        results.append(res)
        print(f"{res['status']:<12} {res['event']:<4} {res['outlet'][:22]:<22} {res['reason']}")
    n_manual = write_manual_list(results, a.out / "manual_save_list.csv")
    counts: dict[str, int] = {}
    for r in results:
        counts[r["status"]] = counts.get(r["status"], 0) + 1
    print("summary:", counts, f"| save by hand: {n_manual} -> {a.out / 'manual_save_list.csv'}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
