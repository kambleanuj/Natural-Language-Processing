"""Named-entity recognition (section A): gazetteer + regular expressions, with entity linking.

Two kinds of entities
1. Name entities from a GAZETTEER (a list of known names with aliases), each linked to one
   canonical id, e.g. "GTA 6", "GTA VI", "Grand Theft Auto VI" -> game:grand_theft_auto_vi.
   Sources, recorded per row in configs/entities/gazetteer.csv:
     ex21        subsidiaries parsed from the latest 10-K Exhibit 21.1 (official list)
     signatures  officers parsed from the 10-K signature page (official)
     filings     game titles parsed from "largest contributors were ..." sentences in releases
     curated     added by Claude from reading the corpus (labels, platforms, competitors,
                 metrics, analysts' firms); status "draft" until Anuj checks them
   Matching: one regular expression with all aliases, longest alias first, so "NBA 2K26"
   wins over "2K" and "Rockstar Games" over "Rockstar" (leftmost-longest match).
   Short or common-word aliases ("2K", "PC") are matched case-sensitively only.
2. Value entities found by REGEX: MONEY, PERCENT, UNITS (copies/units/players), DATE,
   FISCAL_PERIOD ("Q2 FY2027", "fiscal 2026", "second quarter of fiscal year 2027").

Why not only an off-the-shelf model (spaCy)? Generic NER knows PERSON/ORG/MONEY but not that
"2K" is a label, "NBA 2K26" a game, "net bookings" a metric, or that "GTA 6" = "Grand Theft
Auto VI". The fine-tuned transformer NER of section C is compared against this baseline.
"""
from __future__ import annotations

import csv
import re
from dataclasses import dataclass
from pathlib import Path

GAZETTEER_CSV = Path("configs/entities/gazetteer.csv")
GAZ_FIELDS = ["entity_id", "type", "canonical", "aliases", "source", "status", "note"]

_LEGAL = (r"(?:Inc\.|LLC|L\.L\.C\.|Limited|Ltd\.?|S\.L\.U?\.?|GmbH|Oy|B\.V\.|d\.o\.o\.?(?: Beograd)?|ULC|LLP|"
          r"SAS|Pty\.? Ltd\.?|Co\., Ltd\.|SpA|A\.S\.|Pte\. Ltd\.|s\.r\.o\.|Anonim [SŞ]irketi|Corporation|Corp\.|AB|AG|KK|K\.K\.)")


# ---------------------------------------------------------------- building the gazetteer

def parse_subsidiaries(ex21_text: str) -> list[tuple[str, str]]:
    """(company, jurisdiction) pairs from an Exhibit 21.1 text.

    In the extracted text a name is followed by its jurisdiction either on the next line or
    on the same line. A line ending in a legal form (Inc., LLC, ...) is a name; a following
    line without a legal form is its jurisdiction.
    """
    lines = [l.strip() for l in ex21_text.split("\n") if l.strip()]
    start = next((i for i, l in enumerate(lines) if l.startswith("Name Jurisdiction")), 0)
    out, pending = [], None
    # "... ULC dba Visual Concepts Blue Shift" (trade name on the name line) is still a name line
    legal_end = re.compile(_LEGAL + r"(?: (?:dba|t/a) [^,]+)?$")
    # "... Pty Ltd t/a Rockstar Australia Australia": trade name, then jurisdiction, same line;
    # the trade name is matched greedily up to the last word, which is the jurisdiction
    legal_mid = re.compile(r"^(.*?" + _LEGAL + r"(?: t/a .+(?= \S+$))?)\s+(\S.*)$")
    for l in lines[start + 1:]:
        if l.startswith("Name Jurisdiction"):
            continue
        if legal_end.search(l):
            if pending:
                out.append((pending, ""))
            pending = l
            continue
        m = legal_mid.match(l)
        if m and not pending:
            out.append((m.group(1).strip(), m.group(2).strip()))
            continue
        if pending:
            out.append((pending, l))
            pending = None
        elif m:
            out.append((m.group(1).strip(), m.group(2).strip()))
    if pending:
        out.append((pending, ""))
    # one-line "name t/a trade name jurisdiction" with no next-line jurisdiction: last word
    out = [(n.rsplit(" ", 1)[0], n.rsplit(" ", 1)[1]) if (not j and " t/a " in n) else (n, j) for n, j in out]
    return out


def parse_signatures(tenk_text: str) -> list[tuple[str, str]]:
    """(person, title) from "/s/ STRAUSS ZELNICK Chairman and Chief Executive Officer ..." lines."""
    out = []
    for m in re.finditer(r"/s/ ([A-Z][A-Z.\- ]+?) ((?:Chairman|Chief|President|Director|Lead|Senior|Executive|"
                         r"Vice)[^\n(]*)", tenk_text):
        name = " ".join(w.capitalize() if len(w) > 2 else w for w in m.group(1).split())
        title = m.group(2).strip()
        if (name, title) not in out:
            out.append((name, title))
    return out


def slug(s: str) -> str:
    return re.sub(r"[^a-z0-9]+", "_", s.lower()).strip("_")


def load_gazetteer(path: Path = GAZETTEER_CSV) -> list[dict]:
    with path.open(encoding="utf-8", newline="") as f:
        return list(csv.DictReader(f))


# ---------------------------------------------------------------- matching

@dataclass
class Entity:
    start: int
    end: int
    text: str
    type: str
    entity_id: str          # canonical id for gazetteer entities; normalised value for regex ones

    def as_dict(self) -> dict:
        return {"start": self.start, "end": self.end, "text": self.text, "type": self.type,
                "entity_id": self.entity_id}


_CASE_SENSITIVE_MAX = 4     # aliases of up to 4 characters ("2K", "PC", "EA") must match exactly


class GazetteerMatcher:
    def __init__(self, rows: list[dict]):
        self.alias_to = {}
        exact, folded = [], []
        for r in rows:
            for a in [r["canonical"], *[x for x in r["aliases"].split("|") if x]]:
                a = a.strip()
                if not a:
                    continue
                cs = len(a) <= _CASE_SENSITIVE_MAX or "case-sensitive" in r.get("note", "")
                key = a if cs else a.lower()
                self.alias_to.setdefault(key, (r["entity_id"], r["type"]))
                (exact if cs else folded).append(a)

        def alt(xs):
            # longest first: the regex engine tries alternatives left to right
            return "|".join(re.escape(x) for x in sorted(set(xs), key=len, reverse=True))
        # \b does not work next to "!" or "&", so use look-arounds for "not a word character"
        self.rx_folded = re.compile(r"(?<![\w])(" + alt(folded) + r")(?![\w])", re.I) if folded else None
        self.rx_exact = re.compile(r"(?<![\w])(" + alt(exact) + r")(?![\w])") if exact else None

    def find(self, text: str) -> list[Entity]:
        hits = []
        if self.rx_folded:
            for m in self.rx_folded.finditer(text):
                eid, typ = self.alias_to[m.group(1).lower()]
                hits.append(Entity(m.start(), m.end(), m.group(1), typ, eid))
        if self.rx_exact:
            for m in self.rx_exact.finditer(text):
                eid, typ = self.alias_to[m.group(1)]
                hits.append(Entity(m.start(), m.end(), m.group(1), typ, eid))
        return resolve_overlaps(hits)


def resolve_overlaps(ents: list[Entity]) -> list[Entity]:
    """Keep the longest span when two entities overlap ("NBA 2K26" beats "2K")."""
    ents = sorted(ents, key=lambda e: (e.start, -(e.end - e.start)))
    out: list[Entity] = []
    for e in ents:
        if out and e.start < out[-1].end:
            if (e.end - e.start) > (out[-1].end - out[-1].start):
                out[-1] = e
            continue
        out.append(e)
    return out


# ---------------------------------------------------------------- value entities (regex)

_NUM = r"\d{1,3}(?:,\d{3})+(?:\.\d+)?|\d+(?:\.\d+)?"
_SCALE = r"(?:billion|million|thousand|bn|mn|[BMK])\b"
MONTHS = ("January|February|March|April|May|June|July|August|September|October|November|December|"
          "Jan\\.?|Feb\\.?|Mar\\.?|Apr\\.?|Jun\\.?|Jul\\.?|Aug\\.?|Sept?\\.?|Oct\\.?|Nov\\.?|Dec\\.?")
ORD = "first|second|third|fourth"
VALUE_PATTERNS = [
    ("MONEY", re.compile(rf"(?:US)?\$\s?\(?(?:{_NUM})\)?(?:\s?{_SCALE})?|(?:USD|US\$)\s?(?:{_NUM})(?:\s?{_SCALE})?"
                         rf"|(?:{_NUM})\s?(?:billion|million) (?:dollars|USD)|€\s?(?:{_NUM})(?:\s?{_SCALE})?", re.I)),
    ("PERCENT", re.compile(rf"(?:{_NUM})\s?(?:%|percent\b)", re.I)),
    ("UNITS", re.compile(rf"(?:{_NUM})\s?(?:million|m|M|billion)?\s?(?:units|copies|players|pre-orders|members)\b", re.I)),
    ("FISCAL_PERIOD", re.compile(
        rf"\b(?:Three|Six|Nine|Twelve) Months End(?:ed|ing),? (?:{MONTHS}) \d{{1,2}},? \d{{4}}|"
        rf"\bFiscal Year End(?:ed|ing),? (?:{MONTHS}) \d{{1,2}},? \d{{4}}|"
        rf"\bQ[1-4]\s?(?:FY\s?)?'?\d{{2,4}}\b|\bQ[1-4]\b(?=\s+(?:net|results|earnings|revenue|bookings))|\b(?:fiscal|FY)\s?(?:year\s)?(?:20)?\d{{2}}\b|"
        rf"\b(?:{ORD}) (?:fiscal )?quarter(?: of (?:fiscal )?(?:year )?\d{{4}})?|\bfiscal (?:{ORD}) quarter(?: \d{{4}})?", re.I)),
    ("DATE", re.compile(rf"\b(?:{MONTHS}) \d{{1,2}}(?:st|nd|rd|th)?,? \d{{4}}\b|\b\d{{1,2}} (?:{MONTHS}) \d{{4}}\b|"
                        rf"\b\d{{4}}-\d{{2}}-\d{{2}}\b|\b(?:{MONTHS}) \d{{4}}\b")),
]


def find_values(text: str) -> list[Entity]:
    hits = []
    for typ, rx in VALUE_PATTERNS:
        for m in rx.finditer(text):
            s = m.group(0).strip()
            hits.append(Entity(m.start(), m.start() + len(s), s, typ, normalise_value(typ, s)))
    return resolve_overlaps(hits)


def normalise_value(typ: str, s: str) -> str:
    """Comparable form: "$1.6 billion" and "$1,600 million" both become "USD 1600000000"."""
    if typ in ("MONEY", "UNITS"):
        neg = "(" in s
        num = re.search(_NUM, s)
        if not num:
            return s
        v = float(num.group(0).replace(",", ""))
        low = s.lower()
        mult = 1e9 if re.search(r"billion|bn|\db\b", low) else 1e6 if re.search(r"million|mn|\dm\b", low) \
            else 1e3 if re.search(r"thousand|\dk\b", low) else 1
        v = -v * mult if neg else v * mult
        cur = "EUR" if "€" in s else "USD" if typ == "MONEY" else "UNITS"
        return f"{cur} {v:.0f}"
    if typ == "PERCENT":
        num = re.search(_NUM, s)
        return f"PCT {num.group(0)}" if num else s
    return s


# ---------------------------------------------------------------- one call for everything

def extract_entities(text: str, matcher: GazetteerMatcher) -> list[Entity]:
    names = matcher.find(text)
    values = find_values(text)
    # a value inside a name ("NBA 2K26" contains no value, but "Q2 FY2027 Results" might be a
    # product name some day): names win on overlap
    out = resolve_overlaps(names + [v for v in values if not any(v.start < n.end and n.start < v.end for n in names)])
    return out
