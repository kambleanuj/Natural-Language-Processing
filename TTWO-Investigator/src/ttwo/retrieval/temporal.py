"""Time understanding for queries and chunks (temporal queries, section B).

Take-Two's fiscal year ends March 31 (FY2027 = April 2026 - March 2027), so "Q2 FY2027" is
July-September 2026, and its results are published in November 2026. Questions therefore
mean one of two things, and both are supported:
  * the REPORTED period ("Q2 FY2027 net bookings") -> chunks whose document reports that
    quarter (metadata reported_period), or news published within 75 days after the quarter end
    (when results are reported);
  * a CALENDAR time ("in November 2025", "in 2025", "before May 2026") -> publication date.
"latest / most recent / current" -> prefer the newest documents.
"""
from __future__ import annotations

import re
from dataclasses import dataclass, field
from datetime import date, timedelta

ORD = {"first": 1, "second": 2, "third": 3, "fourth": 4, "1st": 1, "2nd": 2, "3rd": 3, "4th": 4}
MONTHS = {m: i for i, m in enumerate(["january", "february", "march", "april", "may", "june", "july", "august",
                                      "september", "october", "november", "december"], 1)}
MONTHS.update({m[:3]: i for m, i in list(MONTHS.items())})


def _fy(y: str) -> int:
    y = int(y)
    return 2000 + y if y < 100 else y


@dataclass
class TimeConstraint:
    quarter: int | None = None          # reported fiscal quarter 1-4
    fiscal_year: int | None = None      # reported fiscal year
    start: date | None = None           # calendar window on publication date
    end: date | None = None
    latest: bool = False
    timeline: bool = False              # "over time", "changed", "history of" -> keep all periods, sort by date
    forward: bool = False               # guidance/outlook question: answered in EARLIER documents
    text: list[str] = field(default_factory=list)

    def empty(self) -> bool:
        return not (self.quarter or self.fiscal_year or self.start or self.end or self.latest or self.timeline)


def parse_query_time(q: str) -> TimeConstraint:
    t = TimeConstraint()
    ql = q.lower()
    m = re.search(r"\bq([1-4])\s*(?:fy\s*'?|fiscal(?: year)?\s*)?(\d{2,4})\b", ql) or \
        re.search(r"\b(first|second|third|fourth|1st|2nd|3rd|4th) (?:fiscal )?quarter (?:of )?(?:fiscal )?(?:year )?(?:fy)?\s*'?(\d{2,4})\b", ql)
    if m:
        t.quarter = int(m.group(1)) if m.group(1).isdigit() else ORD[m.group(1)]
        t.fiscal_year = _fy(m.group(2))
        t.text.append(m.group(0))
    else:
        m = re.search(r"\b(?:fiscal(?: year)?|fy)\s*'?(\d{2,4})\b", ql)
        if m:
            t.fiscal_year = _fy(m.group(1))
            t.text.append(m.group(0))
    m = re.search(r"\b(" + "|".join(MONTHS) + r")\.? (\d{4})\b", ql)
    if m:
        mo, yr = MONTHS[m.group(1)], int(m.group(2))
        t.start = date(yr, mo, 1)
        t.end = (date(yr + (mo == 12), mo % 12 + 1, 1) - timedelta(days=1))
        t.text.append(m.group(0))
    elif not t.fiscal_year:
        m = re.search(r"\b(?:in|during|of) (20\d{2})\b", ql)
        if m:
            t.start, t.end = date(int(m.group(1)), 1, 1), date(int(m.group(1)), 12, 31)
            t.text.append(m.group(0))
    m = re.search(r"\b(before|after|since|until) (?:(" + "|".join(MONTHS) + r")\.? )?(20\d{2})\b", ql)
    if m:
        d = date(int(m.group(3)), MONTHS.get(m.group(2) or "", 1), 1)
        if m.group(1) in ("before", "until"):
            t.start, t.end = None, d
        else:
            t.start, t.end = d, None
        t.text.append(m.group(0))
    if re.search(r"\b(guidance|outlook|forecast\w*|expect\w*|project\w*|guid\w*)\b", ql):
        # "Q3 FY2027 guidance" is published in the Q2 FY2027 report; a first version filtered
        # those documents out (found on the dev set, query Q005)
        t.forward = True
    if re.search(r"\b(latest|most recent|current|currently|now|newest|today)\b", ql):
        t.latest = True
    if re.search(r"\b(over time|timeline|history|changed?|changes|evolv\w*|how many times|each time|delays?)\b", ql):
        t.timeline = True
    return t


def quarter_end(q: int, fy: int) -> date:
    return {1: date(fy - 1, 6, 30), 2: date(fy - 1, 9, 30), 3: date(fy - 1, 12, 31), 4: date(fy, 3, 31)}[q]


def chunk_matches(c: dict, t: TimeConstraint) -> bool:
    """Does a chunk satisfy the constraint? (latest/timeline are orderings, not filters)"""
    pub = date.fromisoformat(c["published"][:10]) if c.get("published") else None
    if t.quarter and t.fiscal_year:
        want = {f"Q{t.quarter} FY{t.fiscal_year}"}
        if t.forward:      # guidance for a quarter is given in the report of the quarter before
            pq, pfy = (t.quarter - 1, t.fiscal_year) if t.quarter > 1 else (4, t.fiscal_year - 1)
            want.add(f"Q{pq} FY{pfy}")
        if c.get("reported_period"):
            if c["reported_period"] not in want:
                return False
        elif pub is None or not (quarter_end(t.quarter, t.fiscal_year) < pub <= quarter_end(t.quarter, t.fiscal_year) + timedelta(days=75)):
            return False
    elif t.fiscal_year:
        rp = c.get("reported_period") or ""
        if rp:
            # an outlook for FY N is first given with the Q4 FY N-1 report
            if not (rp.endswith(f"FY{t.fiscal_year}") or (t.forward and rp == f"Q4 FY{t.fiscal_year - 1}")):
                return False
        elif c.get("fiscal_year_published") != t.fiscal_year:
            return False
    if (t.start or t.end) and pub is not None:
        if t.start and pub < t.start:
            return False
        if t.end and pub > t.end:
            return False
    return True
