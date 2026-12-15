"""
collect_steam.py
Source 2 (Community, replacing Reddit): collect Steam player reviews for
Take-Two's major games -- GTA V, Red Dead Redemption 2, and key 2K titles.

No API key, no login, no captcha needed.
Setup:  pip install requests
Run:    python collect_steam.py
Output: data/steam_raw.json
"""

import requests
import hashlib
import json
import time
from datetime import datetime, timezone
from pathlib import Path

HEADERS = {
    "User-Agent": (
        "Mozilla/5.0 (Macintosh; Intel Mac OS X 10_15_7) "
        "AppleWebKit/537.36 (KHTML, like Gecko) "
        "Chrome/124.0.0.0 Safari/537.36"
    )
}

# Take-Two / Rockstar / 2K games and their Steam appIDs
# (the appid is the number in the game's Steam store URL)
GAMES = {
    "271590": "Grand Theft Auto V",
    "1174180": "Red Dead Redemption 2",
    "8870":    "BioShock Infinite",
    "8190":    "Sid Meier's Civilization V",
    "289070":  "Sid Meier's Civilization VI",
    "49520":   "Borderlands 2",
    "397540":  "Borderlands 3",
    "493200":  "NBA 2K (sample title)",
}

REVIEWS_PER_GAME = 150  # fetched in batches of 100 max per request, paginated via cursor


def make_id(text: str) -> str:
    return hashlib.md5(text.encode()).hexdigest()[:12]


def fetch_reviews_for_game(appid: str, game_name: str, limit: int):
    """Paginate through Steam's review API using its cursor system."""
    collected = []
    cursor = "*"
    url = f"https://store.steampowered.com/appreviews/{appid}"

    while len(collected) < limit:
        params = {
            "json": 1,
            "filter": "recent",
            "language": "english",
            "cursor": cursor,
            "num_per_page": 100,
        }
        resp = requests.get(url, headers=HEADERS, params=params, timeout=10)
        if resp.status_code != 200:
            print(f"    request failed: {resp.status_code}")
            break

        data = resp.json()
        if data.get("success") != 1:
            print("    no more reviews available")
            break

        reviews = data.get("reviews", [])
        if not reviews:
            break

        for r in reviews:
            collected.append({
                "review_id": r.get("recommendationid", ""),
                "text": r.get("review", ""),
                "voted_up": r.get("voted_up", None),   # True = thumbs up, False = thumbs down
                "votes_helpful": r.get("votes_up", 0),
                "playtime_hours": round(r.get("author", {}).get("playtime_forever", 0) / 60, 1),
                "timestamp": r.get("timestamp_created", 0),
            })

        cursor = data.get("cursor", "")
        if not cursor:
            break

        time.sleep(1)  # politeness delay between pages

    return collected[:limit]


def collect():
    docs = {}

    for appid, game_name in GAMES.items():
        print(f"\n  {game_name} (appid {appid})")
        reviews = fetch_reviews_for_game(appid, game_name, REVIEWS_PER_GAME)
        print(f"    {len(reviews)} reviews fetched")

        for r in reviews:
            doc_id = make_id(f"steam_{r['review_id']}")
            sentiment_label = "positive" if r["voted_up"] else "negative"
            docs[doc_id] = {
                "id": doc_id,
                "source": "steam",
                "source_type": "community",
                "outlet": f"Steam ({game_name})",
                "title": f"Steam review: {game_name} ({sentiment_label})",
                "text": r["text"],
                "url": f"https://steamcommunity.com/app/{appid}/reviews/",
                "published": datetime.fromtimestamp(
                    r["timestamp"], tz=timezone.utc
                ).isoformat() if r["timestamp"] else "",
                "voted_up": r["voted_up"],          # pre-labeled sentiment -- very useful later
                "votes_helpful": r["votes_helpful"],
                "playtime_hours": r["playtime_hours"],
                "query": game_name,
                "collected_at": datetime.now(timezone.utc).isoformat(),
            }

        time.sleep(1)

    return list(docs.values())


if __name__ == "__main__":
    Path("data").mkdir(exist_ok=True)
    documents = collect()
    out = Path("data/steam_raw.json")
    out.write_text(json.dumps(documents, indent=2, ensure_ascii=False))
    print(f"\nSaved {len(documents)} unique Steam review documents -> {out}")
