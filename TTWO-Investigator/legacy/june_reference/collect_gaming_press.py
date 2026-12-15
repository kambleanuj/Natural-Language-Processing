"""
collect_gaming_press.py
Source 5 (Bonus): Specialized gaming-press coverage of Take-Two / Rockstar.

IMPORTANT FIX from v1: Google News RSS returns redirect URLs
(news.google.com/...) in the <link> field, NOT the real publisher URL. This
means we cannot verify which site an article came from just by looking at
the URL. Instead, we use the <source> tag that Google News RSS attaches to
every item, which feedparser exposes as entry.source.title (the real outlet
name, e.g. "IGN") and entry.source.href (the outlet's real homepage domain).
We now filter on THAT, not on the URL, and we print outlet verification so
we can trust the count instead of assuming it.
"""

import feedparser
import hashlib
import json
import time
import urllib.parse
from datetime import datetime, timezone
from pathlib import Path
from collections import Counter

GAMING_SITES = [
    "ign.com",
    "gamespot.com",
    "polygon.com",
    "eurogamer.net",
    "kotaku.com",
    "pcgamer.com",
    "gamesradar.com",
    "videogameschronicle.com",
]

TOPICS = [
    "Take-Two Interactive",
    "Rockstar Games",
    "Grand Theft Auto VI",
    "GTA 6",
    "NBA 2K",
    "Red Dead Redemption",
]

GOOGLE_NEWS_RSS = "https://news.google.com/rss/search?q={query}&hl=en-US&gl=US&ceid=US:en"


def make_id(text: str) -> str:
    return hashlib.md5(text.encode()).hexdigest()[:12]


def get_real_outlet(entry) -> str:
    """
    Pull the REAL publisher name/domain from the <source> tag Google News
    attaches to each item -- NOT from entry.link, which is a Google redirect
    URL and tells us nothing about the actual publisher.
    """
    source = entry.get("source", {})
    if isinstance(source, dict):
        href = source.get("href", "")
        title = source.get("title", "")
        return href if href else title
    return ""


def collect():
    docs = {}
    outlet_counter = Counter()
    rejected_count = 0

    for site in GAMING_SITES:
        for topic in TOPICS:
            raw_query = f'"{topic}" site:{site}'
            query = urllib.parse.quote(raw_query)
            url = GOOGLE_NEWS_RSS.format(query=query)

            print(f"  [{site}] '{topic}' ...", end=" ")
            feed = feedparser.parse(url)
            n_before = len(docs)

            for entry in feed.entries:
                link = entry.get("link", "")
                title = entry.get("title", "")
                if not link or not title:
                    continue

                real_outlet = get_real_outlet(entry)

                # VERIFY: only keep this article if the real outlet source
                # actually matches the site we searched for. This is the
                # fix -- we no longer trust the search filter blindly.
                if site not in real_outlet.lower():
                    rejected_count_local = True
                    continue

                doc_id = make_id(link)
                if doc_id in docs:
                    continue

                outlet_counter[real_outlet] += 1
                docs[doc_id] = {
                    "id": doc_id,
                    "source": "gaming_press",
                    "source_type": "specialist_press",
                    "outlet": real_outlet,
                    "title": title,
                    "text": entry.get("summary", ""),
                    "url": link,  # NOTE: this is a Google redirect link, not the publisher URL
                    "published": entry.get("published", ""),
                    "query": raw_query,
                    "collected_at": datetime.now(timezone.utc).isoformat(),
                }

            print(f"+{len(docs) - n_before} verified (total {len(docs)})")
            time.sleep(0.5)

    print("\nVerified outlet breakdown:")
    for outlet, count in outlet_counter.most_common(20):
        print(f"  {outlet}: {count}")

    return list(docs.values())


if __name__ == "__main__":
    Path("data").mkdir(exist_ok=True)
    documents = collect()
    out = Path("data/gaming_press_raw.json")
    out.write_text(json.dumps(documents, indent=2, ensure_ascii=False))
    print(f"\nSaved {len(documents)} VERIFIED gaming-press documents -> {out}")
