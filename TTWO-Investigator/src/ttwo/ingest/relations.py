"""Relationship extraction (section A): sentence-level patterns over the extracted entities.

Relations (each with the evidence sentence, its document and character offsets):
  subsidiary_of   (subsidiary, Take-Two)          from the Exhibit 21.1 list (+ jurisdiction)
  has_role        (person, title, organisation)   "Strauss Zelnick, Chairman and CEO of ..."
  metric_value    (subject, metric, value, kind, period)
                  "Net Bookings were $1.60 billion" -> (Take-Two, net bookings, USD 1.6e9, level,
                  Q2 FY2027). kind: level / change (a % with up/down words) / prior ("compared to
                  $1.77 billion") / guidance (outlook sentences). This is what section E compares.
  release_date    (game, date)                    "GTA VI ... will release on May 26, 2026"
  develops        (label or studio, game)         "Rockstar's Grand Theft Auto VI", "X from Y"

How a metric is paired with its value: inside one sentence, each value (money/percent) is given
to the nearest METRIC entity to its LEFT with no other metric in between, at most 120
characters away. Simple and explainable; the known failure is tables flattened into text,
where the "sentence" is a row of numbers (reported by `kind = table_row`, kept apart).

Period: a FISCAL_PERIOD in the same sentence wins; otherwise the document's reported quarter
(metadata) is used and marked period_source = "document" (an inference, not a statement).
"""
from __future__ import annotations

import re

from ttwo.ingest.entities import Entity

_ABBREV = re.compile(r"(?:\b(?:Inc|Ltd|Co|Corp|No|vs|approx|Mr|Ms|Dr|St|Jan|Feb|Mar|Apr|Jun|Jul|Aug|Sept?|Oct|Nov|Dec)"
                     r"|\bU\.S|\bU\.K|\be\.g|\bi\.e|\b[A-Z])\.$")
_SPLIT = re.compile(r"(?<=[.!?])[\"”’)]*\s+(?=[\"“‘(]?[A-Z0-9•$])|\n\s*\n|\n(?=•)")


def sentences(text: str) -> list[tuple[int, int]]:
    """(start, end) spans. A small rule splitter: end punctuation + space + capital/digit,
    blank lines, bullets. Abbreviations ("Inc.", "Nov.", "U.S.", initials) do not end a sentence."""
    spans, start = [], 0
    for m in _SPLIT.finditer(text):
        if _ABBREV.search(text[max(start, m.start() - 6):m.start()]):
            continue
        if text[start:m.start()].strip():
            spans.append((start, m.start()))
        start = m.end()
    if text[start:].strip():
        spans.append((start, len(text)))
    return spans


DOWN = r"(?:decreas\w*|declin\w*|fell|fall\w*|down|drop\w*|lower|loss|slipp\w*|shrank|plung\w*|sank|tank\w*)"
UP = r"(?:increas\w*|grew|grow\w*|rose|rise\w*|up|higher|gain\w*|climb\w*|jump\w*|surg\w*)"
GUIDANCE = re.compile(r"(?i)\b(?:expect\w*|outlook|guidance|forecast\w*|project\w*|anticipat\w*|guid\w*)\b")
PRIOR = re.compile(r"(?i)\b(?:compared (?:to|with)|versus|vs\.?|a year earlier|year-ago|last year|prior year)\b")
LAUNCH = re.compile(r"(?i)\b(?:releas\w*|launch\w*|coming|arriv\w*|out on|available|delay\w*|moved to|set for|"
                    r"slated|debut\w*|ship\w*|pushed)\b")


def _between(text: str, a: int, b: int) -> str:
    return text[min(a, b):max(a, b)]


def metric_values(text: str, sent: tuple[int, int], ents: list[Entity], doc_period: str | None) -> list[dict]:
    s0, s1 = sent
    se = [e for e in ents if s0 <= e.start < s1]
    metrics = [e for e in se if e.type == "METRIC"]
    values = [e for e in se if e.type in ("MONEY", "PERCENT")]
    if not metrics or not values:
        return []
    stext = text[s0:s1]
    toks = stext.split()
    # share of tokens that are numbers, "$", "%" or parentheses: prose sentences stay well
    # below 0.25; flattened table rows ("$ 1,417.2 96 % $ 1,371.6 95 %") are far above
    numeric_share = sum(bool(re.fullmatch(r"[$%()]*[\d.,]+[%)]*|[$%()]+", t)) for t in toks) / max(1, len(toks))
    periods = [e for e in se if e.type == "FISCAL_PERIOD"]
    subjects = [e for e in se if e.type in ("GAME", "LABEL", "STUDIO", "ORG")
                and e.entity_id != "org:u_s_securities_and_exchange_commission"]
    out = []
    for v in values:
        # candidate metrics: nearest to the LEFT (<=120 chars, "Net Bookings were $1.60 billion"),
        # or directly to the RIGHT after at most a few small words ("$1.74 billion in revenue")
        left = [m for m in metrics if m.end <= v.start and v.start - m.end <= 120]
        right = [m for m in metrics if m.start >= v.end and re.fullmatch(
            r"\s*(?:in|of|for)?\s*(?:(?:total|GAAP|annual|quarterly)\s+)?", text[v.end:m.start], re.I)]
        if right:
            m = right[0]
        elif left:
            m = left[-1]
            # another value between the metric and this value that is closer to a different
            # metric on its right? then this value belongs to that one ("EPS of 62 cents on
            # $1.74 billion in revenue")
        else:
            continue
        metric_id = m.entity_id
        # "$1.52 per share" / "$1.30-$1.44 per share" is earnings per share, whatever metric
        # was named before it ("GAAP net loss was $262.0 million, or $1.52 per share")
        if re.match(r"\s*(?:(?:-|to)\s*\$?[\d.]+\s*)?per (?:diluted )?share", text[v.end:v.end + 30], re.I):
            metric_id = "metric:earnings_per_share"
        gap = _between(text, m.end, v.start) if m.end <= v.start else ""
        before_v = text[max(s0, v.start - 40):v.start]
        if re.search(r"(?i)\b(?:accounted for|share of|% of total)\b", text[max(s0, v.start - 25):v.start]) or \
                re.match(r"\s*of (?:our )?(?:total|the total)", text[v.end:v.end + 20], re.I):
            kind = "share"
        elif PRIOR.search(before_v):
            kind = "prior"
        elif v.type == "PERCENT" and (re.search(rf"(?i)\b{DOWN}\b", gap) or re.search(rf"(?i)\b{UP}\b", gap)):
            kind = "change_down" if re.search(rf"(?i)\b{DOWN}\b", gap) else "change_up"
        elif GUIDANCE.search(text[s0:v.start]) or re.match(
                r"[\s$\d.,\-–to]*(?:billion|million)?\s*(?:guidance|outlook|forecast)", text[v.end:v.end + 40], re.I):
            # only values AFTER the guidance word: in "Net Bookings of $1.35 billion, above our
            # guidance range of $1.27 to $1.32 billion" the $1.35 billion is the actual result
            kind = "guidance"
        else:
            kind = "level"
        if numeric_share > 0.25:
            kind = "table_row"
        # subject: a game/label/studio just before the metric, or "for X" / "from our X" after it
        subj_left = [x for x in subjects if x.end <= m.start and m.start - x.end <= 60]
        after_m = [x for x in subjects if x.start >= m.end and re.fullmatch(
            r"\s*(?:for|from|of)\s+(?:the\s+|our\s+)?", text[m.end:x.start], re.I)]
        pick = after_m[0] if after_m else (subj_left[-1] if subj_left else None)
        subject = pick.entity_id if pick is not None and pick.type in ("GAME", "LABEL", "STUDIO") else \
            "org:take_two_interactive_software_inc"
        if periods:
            p = min(periods, key=lambda x: abs(x.start - v.start))
            period, psrc = p.text.replace("\n", " "), "sentence"
        else:
            period, psrc = doc_period, "document"
        out.append({"relation": "metric_value", "subject": subject, "metric": metric_id,
                    "value": v.text.replace("\n", " "), "value_norm": v.entity_id, "kind": kind,
                    "period": period, "period_source": psrc, "sentence": [s0, s1]})
    return out


ROLE = re.compile(r"(?i)\b(Chairman and Chief Executive Officer|Chairman and CEO|Chief Executive Officer|CEO|"
                  r"Chief Financial Officer|CFO|President|Chief Operating Officer|COO|co-founder|founder)\b")


def roles(text: str, sent: tuple[int, int], ents: list[Entity]) -> list[dict]:
    """The title must touch the name: "Strauss Zelnick, Take-Two's Chairman and CEO" (title after
    the name, at most 30 characters of gap) or "Chairman and CEO Strauss Zelnick" (title right
    before the name). A first version used a +-60 character window and gave Karl Slatoff the
    title of the person named just before him."""
    s0, s1 = sent
    se = sorted([e for e in ents if s0 <= e.start < s1], key=lambda e: e.start)
    people = [e for e in se if e.type == "PERSON"]
    out = []
    for k, p in enumerate(people):
        nxt = people[k + 1].start if k + 1 < len(people) else s1
        after = text[p.end:min(nxt, p.end + 80)]
        m = re.match(r"\s*,?\s*(?:(?:the|our|Take-Two[’']s|Rockstar[’']s)\s+)?" + ROLE.pattern[4:], after, re.I)
        before = text[max(s0, p.start - 60):p.start]
        mb = re.search(ROLE.pattern[4:] + r"\s*$", before, re.I)
        title = m.group(1) if m else (mb.group(1) if mb else None)
        if not title:
            continue
        orgs = [e for e in se if e.type in ("ORG", "LABEL") and abs(e.start - p.start) < 120]
        org = min(orgs, key=lambda e: abs(e.start - p.start)).entity_id if orgs else "org:take_two_interactive_software_inc"
        out.append({"relation": "has_role", "subject": p.entity_id, "role": title, "object": org,
                    "sentence": [s0, s1]})
    return out


def release_dates(text: str, sent: tuple[int, int], ents: list[Entity]) -> list[dict]:
    """GAME ... launch verb ... DATE (or DATE ... launch verb ... GAME), at most 120 characters
    apart, with the verb BETWEEN them. Release-schedule tables (game | platforms | date) have
    no verb between and are skipped: a first version paired dates with the nearest game in such
    tables and produced wrong pairs (e.g. an acquisition date as a release date)."""
    s0, s1 = sent
    se = [e for e in ents if s0 <= e.start < s1]
    games = [e for e in se if e.type == "GAME"]
    stext = text[s0:s1]
    out = []
    for d in (e for e in se if e.type == "DATE"):
        cands = [g for g in games if abs(g.start - d.start) <= 120 and LAUNCH.search(_between(text, g.end, d.start)
                                                                                    if g.end <= d.start else _between(text, d.end, g.start))]
        if not cands:
            continue
        g = min(cands, key=lambda e: abs(e.start - d.start))
        out.append({"relation": "release_date", "subject": g.entity_id, "date": d.text.replace("\n", " "),
                    "delayed": bool(re.search(r"(?i)\bdelay\w*|moved|pushed|postpon\w*", stext)), "sentence": [s0, s1]})
    return out


def develops(text: str, sent: tuple[int, int], ents: list[Entity]) -> list[dict]:
    s0, s1 = sent
    se = sorted([e for e in ents if s0 <= e.start < s1], key=lambda e: e.start)
    out = []
    for a, b in zip(se, se[1:]):
        gap = text[a.end:b.start]
        if a.type in ("LABEL", "STUDIO") and b.type == "GAME" and re.fullmatch(r"\s*[’']s?\s*", gap):
            out.append({"relation": "develops", "subject": a.entity_id, "object": b.entity_id, "sentence": [s0, s1]})
        if a.type == "GAME" and b.type in ("LABEL", "STUDIO") and re.fullmatch(r"\s*(?:,\s*)?(?:from|by|developed by|"
                                                                                r"published by)\s*", gap):
            out.append({"relation": "develops", "subject": b.entity_id, "object": a.entity_id, "sentence": [s0, s1]})
    return out


def extract_relations(text: str, ents: list[Entity], doc_period: str | None = None) -> list[dict]:
    out = []
    for sent in sentences(text):
        out += metric_values(text, sent, ents, doc_period)
        out += roles(text, sent, ents)
        out += release_dates(text, sent, ents)
        out += develops(text, sent, ents)
    return out
