"""Build configs/entities/gazetteer.csv from the frozen snapshot plus a curated list.

Official sources are parsed from the filings (subsidiaries: latest 10-K Exhibit 21.1;
officers: 10-K signature page; game titles: "largest contributors ... were" sentences).
CURATED rows were written by Claude after counting mentions in the corpus (every curated name
occurs at least once); they are status "draft" until Anuj checks them. Rows Anuj edits by
hand should get status "checked"; re-running this script keeps those rows unchanged.

People: only company executives (CLAUDE.md rule 8). Journalists and analysts are not stored
as person entities; their firms (Circana, Sensor Tower, Newzoo) are organisations.
"""
from __future__ import annotations

import csv
import json
import re
import sys
from pathlib import Path

from ttwo.ingest.entities import GAZ_FIELDS, GAZETTEER_CSV, parse_signatures, parse_subsidiaries, slug

SNAP_DOCS = Path("data/snapshots/snap_2026-12-11b/processed/docs.jsonl")

# (type, canonical, aliases, note)
CURATED = [
    ("ORG", "Take-Two Interactive Software, Inc.", "Take-Two|Take-Two Interactive|Take Two Interactive|"
     "Take-Two Interactive Software|Take Two|TTWO", "the company itself"),
    ("LABEL", "Rockstar Games", "Rockstar", "label"), ("LABEL", "2K", "2K Games", "label"),
    ("LABEL", "Zynga", "", "label (mobile)"), ("LABEL", "Gearbox", "Gearbox Software|Gearbox Entertainment", "label/studio"),
    ("STUDIO", "Firaxis Games", "Firaxis", ""), ("STUDIO", "Ghost Story Games", "", ""),
    ("STUDIO", "Hangar 13", "", ""), ("STUDIO", "Visual Concepts", "", ""), ("STUDIO", "Cat Daddy Games", "Cat Daddy", ""),
    ("STUDIO", "31st Union", "", ""), ("STUDIO", "Nordeus", "", ""), ("STUDIO", "Socialpoint", "Social Point", ""),
    ("STUDIO", "Rollic", "Rollic Games", ""), ("STUDIO", "Small Giant Games", "", ""), ("STUDIO", "NaturalMotion", "", ""),
    ("STUDIO", "Gram Games", "", ""), ("ORG", "Chartboost", "", "ad tech (Zynga)"),
    ("PERSON", "Strauss Zelnick", "Zelnick", "Chairman and CEO"), ("PERSON", "Karl Slatoff", "Slatoff", "President"),
    ("PERSON", "Lainie Goldstein", "Goldstein", "CFO"), ("PERSON", "Sam Houser", "", "Rockstar co-founder"),
    ("PERSON", "Dan Houser", "", "Rockstar co-founder (left 2020)"),
    ("GAME", "Grand Theft Auto VI", "GTA VI|GTA 6|GTA6|Grand Theft Auto 6", ""),
    ("GAME", "Grand Theft Auto V", "GTA V|GTA 5|Grand Theft Auto 5", ""),
    ("GAME", "Grand Theft Auto Online", "GTA Online", ""), ("GAME", "Grand Theft Auto", "GTA", "franchise"),
    ("GAME", "Red Dead Redemption 2", "", ""), ("GAME", "Red Dead Online", "", ""),
    ("GAME", "Red Dead Redemption", "", "game / franchise"),
    ("GAME", "NBA 2K24", "", ""), ("GAME", "NBA 2K25", "", ""), ("GAME", "NBA 2K26", "", ""), ("GAME", "NBA 2K27", "", ""),
    ("GAME", "NBA 2K", "", "franchise"), ("GAME", "WWE 2K24", "", ""), ("GAME", "WWE 2K25", "", ""),
    ("GAME", "WWE 2K26", "", ""), ("GAME", "WWE 2K", "", "franchise"), ("GAME", "PGA 2K", "PGA 2K25", ""),
    ("GAME", "TopSpin 2K25", "TopSpin", ""), ("GAME", "Borderlands 4", "", ""), ("GAME", "Borderlands", "", "franchise"),
    ("GAME", "Mafia: The Old Country", "Mafia : The Old Country", ""), ("GAME", "Mafia", "", "franchise; case-sensitive"),
    ("GAME", "Sid Meier's Civilization VII", "Civilization VII|Sid Meier’s Civilization VII", ""),
    ("GAME", "BioShock", "", "franchise"), ("GAME", "XCOM", "", "franchise"), ("GAME", "Judas", "", "case-sensitive"),
    ("GAME", "Toon Blast", "", ""), ("GAME", "Toy Blast", "", ""), ("GAME", "Empires & Puzzles", "", ""),
    ("GAME", "Match Factory!", "Match Factory", ""), ("GAME", "Color Block Jam", "", ""),
    ("GAME", "Words With Friends", "", ""), ("GAME", "Merge Dragons!", "Merge Dragons", ""),
    ("GAME", "Zynga Poker", "", ""), ("GAME", "Top Goal", "", ""),
    ("PLATFORM", "PlayStation 5", "PS5", ""), ("PLATFORM", "PlayStation 5 Pro", "PS5 Pro", ""),
    ("PLATFORM", "PlayStation 4", "PS4", ""),
    ("PLATFORM", "Xbox Series X|S", "Xbox Series X/S|Xbox Series X and S|Xbox Series X|Xbox Series S|XBSX", ""),
    ("PLATFORM", "Xbox One", "", ""), ("PLATFORM", "Nintendo Switch 2", "Switch 2", ""),
    ("PLATFORM", "Nintendo Switch", "", ""), ("PLATFORM", "PC", "", "case-sensitive"), ("PLATFORM", "Steam", "", "case-sensitive (steam)"),
    ("ORG", "Sony", "Sony Interactive Entertainment|Sony Group", ""), ("ORG", "Microsoft", "", ""),
    ("ORG", "Nintendo", "", "company (platform names are longer and win)"), ("ORG", "Electronic Arts", "EA", ""),
    ("ORG", "Ubisoft", "", ""), ("ORG", "Nexon", "", ""), ("ORG", "Tencent", "", ""), ("ORG", "Embracer", "Embracer Group", ""),
    ("ORG", "Activision", "Activision Blizzard", ""), ("ORG", "Valve", "", "case-sensitive (valve)"), ("ORG", "Epic Games", "", ""),
    ("ORG", "Netflix", "", ""), ("ORG", "Sensor Tower", "", "market data firm"), ("ORG", "Circana", "", "market data firm"),
    ("ORG", "Newzoo", "", "market data firm"),
    ("ORG", "U.S. Securities and Exchange Commission", "Securities and Exchange Commission|SEC", "regulator"),
    ("METRIC", "Net Bookings", "net bookings|bookings", "non-GAAP operating metric"),
    ("METRIC", "GAAP net revenue", "net revenue|GAAP revenue|net revenues|GAAP net revenues", "GAAP"),
    ("METRIC", "revenue (unspecified)", "revenue|revenues", "word used loosely in news; may mean bookings or retail sales"),
    ("METRIC", "recurrent consumer spending", "RCS", ""),
    ("METRIC", "net loss", "GAAP net loss", ""), ("METRIC", "net income", "GAAP net income", ""),
    ("METRIC", "earnings per share", "EPS|loss per share|diluted loss per share|diluted net loss per share", ""),
    ("METRIC", "operating cash flow", "net cash from operating activities|cash from operations", ""),
    ("METRIC", "adjusted EBITDA", "Adjusted Unrestricted Operating Cash Flow", ""),
    ("METRIC", "goodwill impairment", "goodwill impairment charge", ""),
    ("METRIC", "capital expenditures", "capital expenditure|capex", "added 2026-12-11 (gap found by the contradiction checker)"),
    ("METRIC", "retail sales", "day-one retail sales|day one retail sales", "consumer spending at retail, not company revenue"),
]


def build(docs: list[dict]) -> list[dict]:
    rows = []
    seen = set()

    def add(typ, canonical, aliases, source, note=""):
        eid = f"{typ.lower()}:{slug(canonical)}"
        if eid in seen:
            return
        seen.add(eid)
        rows.append({"entity_id": eid, "type": typ, "canonical": canonical, "aliases": aliases, "source": source,
                     "status": "official" if source in ("ex21", "signatures") else "draft", "note": note})
    for typ, can, al, note in CURATED:
        add(typ, can, al, "curated", note)
    ex = sorted([d for d in docs if d["norm"]["doc_type"] == "10-K/EX-21.1"], key=lambda d: d["published"])[-1]
    for name, jur in parse_subsidiaries(ex["text"]):
        add("SUBSIDIARY", name, "", "ex21", f"jurisdiction: {jur}; listed in 10-K filed {ex['published']}")
    tenk = sorted([d for d in docs if d["norm"]["doc_type"] == "10-K"], key=lambda d: d["published"])[-1]
    for name, title in parse_signatures(tenk["text"]):
        if f"person:{slug(name)}" in seen:
            for r in rows:
                if r["entity_id"] == f"person:{slug(name)}":
                    r["source"], r["status"], r["note"] = "signatures", "official", title
        else:
            add("PERSON", name, "", "signatures", title)
    return rows


def main() -> int:
    docs = [json.loads(l) for l in SNAP_DOCS.read_text(encoding="utf-8").splitlines() if l.strip()]
    rows = build(docs)
    if GAZETTEER_CSV.exists():                       # keep Anuj's checked rows
        old = {r["entity_id"]: r for r in csv.DictReader(GAZETTEER_CSV.open(encoding="utf-8"))}
        rows = [old[r["entity_id"]] if old.get(r["entity_id"], {}).get("status") == "checked" else r for r in rows]
    GAZETTEER_CSV.parent.mkdir(parents=True, exist_ok=True)
    with GAZETTEER_CSV.open("w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=GAZ_FIELDS)
        w.writeheader()
        w.writerows(rows)
    from collections import Counter
    print(len(rows), dict(Counter(r["type"] for r in rows)), dict(Counter(r["status"] for r in rows)))
    return 0


if __name__ == "__main__":
    sys.exit(main())
