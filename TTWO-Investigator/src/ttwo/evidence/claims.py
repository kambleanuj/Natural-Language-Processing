"""Turn a statement (claim) into a structured FACT that can be compared with another fact.

A fact answers: WHAT is measured (metric, and on which basis), for WHOM (subject / scope), WHEN
(period or point in time), HOW MUCH (normalised values), and WHO says so (company report vs
third-party estimate vs press). Two claims can only contradict each other if they talk about the
same what/whom/when; otherwise the difference has an explanation (different period, scope,
source or terminology), which is exactly the distinction the brief asks for in section E.

Inputs: the claim text (usually the evidence quote), a wider CONTEXT window from the same
document (the quote "decreased 9%" alone does not say what decreased), and document metadata
(publisher, publication date, reported quarter, source family).
"""
from __future__ import annotations

import re
from dataclasses import asdict, dataclass, field
from datetime import date

from ttwo.ingest import entities as E
from ttwo.retrieval.router import normalise_period

FRANCHISES = {"game:grand_theft_auto", "game:nba_2k", "game:wwe_2k", "game:red_dead_redemption", "game:borderlands",
              "game:mafia", "game:bioshock", "game:xcom", "game:pga_2k"}
REVENUE_FAMILY = {"metric:net_bookings", "metric:gaap_net_revenue", "metric:revenue_unspecified", "metric:retail_sales"}
ESTIMATE_CUES = re.compile(r"(?i)\b(estimat\w*|according to (?:analyst|sensor tower|circana|newzoo)|sensor tower|analysts?\b|"
                           r"reportedly|rumou?r|projected by|forecast by|tracker)\b")
STOCK_CUES = re.compile(r"(?i)\b(shares?|stock|ttwo)\b[^.]{0,40}\b(fell|rose|dropped|gained|climbed|sank|slipped|"
                        r"jumped|tanked|declined|up|down)\b|\b(fell|rose|dropped|gained|sank|slipped)\b[^.]{0,30}\b(shares?|stock)\b")
UNITS_SOLD_CUES = re.compile(r"(?i)\b(sold|sell-in|sold-in|copies|units|pre-orders?)\b")
WINDOW_CUES = [("day_one", re.compile(r"(?i)\b(day one|day-one|first day|first 24 hours|launch day|on day 1)\b")),
               ("month_end", re.compile(r"(?i)\bby the (?:time|end of) (?:\w+ )?(?:ended|month)|by the time \w+ ended|end of (?:the )?month\b")),
               ("pre_release", re.compile(r"(?i)\b(pre-release|before (?:its )?(?:launch|release)|pre-orders?)\b")),
               ("regular_session", re.compile(r"(?i)\bregular (?:trading )?session|to close at\b")),
               ("after_hours", re.compile(r"(?i)\bafter[- ]hours|extended trading\b")),
               ("intraday", re.compile(r"(?i)\b\d{1,2}:\d{2} ?[ap]\.?m\b"))]
SCOPE_CUES = [("series", re.compile(r"(?i)\b(the )?series\b")), ("platform", re.compile(r"(?i)\b(PS5|PlayStation|Xbox|PC|mobile)\b")),
              ("label", re.compile(r"(?i)\b(Rockstar Games|2K|Zynga)\b(?! Games Inc)"))]
BASIS_BOOKINGS = re.compile(r"(?i)net bookings from recurrent consumer spending|of total net bookings")
BASIS_GAAP = re.compile(r"(?i)of total gaap net revenue|recurrent consumer spending\W+(?:decreased|increased|grew|declined)")


@dataclass
class Fact:
    text: str
    metric: str | None = None
    basis: str | None = None                       # "gaap" / "bookings" for metrics measured on two bases
    subject: str = "org:take_two_interactive_software_inc"
    scope: str = "company"                         # company / game / series / platform / label
    explicit: bool = False                         # subject/scope stated (quote, qualifier, or company report)
    values: list[tuple[str, float, float]] = field(default_factory=list)   # (unit, value, rounding tolerance)
    change: tuple[str, float, float] | None = None   # signed percent change, tolerance
    dates: list[str] = field(default_factory=list) # dates stated in the claim (e.g. release dates)
    period: set[str] = field(default_factory=set)  # {"Q2", "FY2027"}
    window: str | None = None                      # day_one / month_end / pre_release / sessions
    published: str = ""
    publisher: str = ""
    source_kind: str = "report"                    # report (company/SEC) / press / estimate
    measure: str | None = None                     # stock_move / units_sold / release_date / amount

    def as_dict(self) -> dict:
        d = asdict(self)
        d["period"] = sorted(self.period)
        return d


def _decimals(num: str) -> int:
    return len(num.split(".")[1]) if "." in num else 0


def build_fact(quote: str, context: str, meta: dict, matcher: E.GazetteerMatcher) -> Fact:
    # whitespace-normalise both, otherwise PDF line breaks make the quote "not found" in its own
    # context and every context cue is silently lost (bug found 2026-12-11)
    quote, context = " ".join(quote.split()), " ".join(context.split())
    f = Fact(text=quote, published=meta.get("published", ""), publisher=meta.get("publisher", ""))
    fam = meta.get("source_family", "")
    f.source_kind = "report" if fam in ("sec", "company_ir") else "press"
    ents_q = E.extract_entities(quote, matcher)
    ents_c = E.extract_entities(context, matcher)
    qpos = context.find(quote[:40]) if quote[:40] in context else -1
    local = context[max(0, qpos - 120):qpos + len(quote) + 80] if qpos >= 0 else quote
    # third-party ESTIMATE only if the claim's own number is estimated; "beating the Zacks
    # Consensus Estimate" reports an actual result compared with an estimate (fixed 2026-12-11)
    local_wo_consensus = re.sub(r"(?i)consensus estimate", "", local)
    if ESTIMATE_CUES.search(local_wo_consensus) and fam not in ("sec", "company_ir"):
        f.source_kind = "estimate"
    # metric: in the quote if possible, otherwise the metric closest BEFORE the quote in the context
    metrics_q = [e for e in ents_q if e.type == "METRIC"]
    metrics_c = [e for e in ents_c if e.type == "METRIC" and (qpos < 0 or e.start <= qpos + len(quote))]
    m = metrics_q[0] if metrics_q else (min(metrics_c, key=lambda e: abs(e.start - max(qpos, 0))) if metrics_c else None)
    f.metric = m.entity_id if m else None
    if re.search(r"(?i)per (?:diluted )?share", quote):
        f.metric = "metric:earnings_per_share"
    if f.metric == "metric:recurrent_consumer_spending" or "recurrent consumer spending" in quote.lower():
        f.metric = "metric:recurrent_consumer_spending"
        f.basis = "bookings" if BASIS_BOOKINGS.search(quote) or BASIS_BOOKINGS.search(context) and not BASIS_GAAP.search(quote) \
            else "gaap" if BASIS_GAAP.search(quote) or BASIS_GAAP.search(context) else None
    # subject / scope: a game, label or platform named in the quote (or right before it)
    for e in ents_q:
        if e.type in ("GAME", "LABEL", "STUDIO"):
            f.subject = e.entity_id
            f.scope = "series" if e.entity_id in FRANCHISES else "game" if e.type == "GAME" else "label"
            f.explicit = True
            break
    if f.subject == "org:take_two_interactive_software_inc" and qpos >= 0:
        before = [e for e in ents_c if e.type in ("GAME", "LABEL", "STUDIO") and qpos - 150 <= e.start < qpos]
        if before:
            e = before[-1]
            f.subject = e.entity_id
            f.scope = "series" if e.entity_id in FRANCHISES else "game" if e.type == "GAME" else "label"
    for name, rx in SCOPE_CUES:
        if rx.search(quote) and (name != "label" or f.scope == "company"):
            if name == "platform" and not re.search(r"(?i)\bon (PS5|PlayStation|Xbox)|PS5\b", quote):
                continue
            f.scope = name if f.scope == "company" or name == "series" else f.scope
            f.explicit = True
            break
    if re.search(r"(?i)\b(PS5|PlayStation|Xbox)\b[^.]{0,40}$", context[max(0, qpos - 80):qpos] if qpos >= 0 else ""):
        f.scope, f.explicit = "platform", True
    if f.explicit is False and f.source_kind == "report" and f.metric and f.subject == "org:take_two_interactive_software_inc":
        f.explicit = True       # a company report's metric without a named subject is the company total
    # values (normalised) and stated change
    for e in E.find_values(quote):
        num = re.search(r"\d[\d,]*(?:\.\d+)?", e.text)
        if e.type in ("MONEY", "UNITS") and num:
            unit, v = e.entity_id.split()
            raw = float(num.group(0).replace(",", ""))
            scale = float(v) / raw if raw else 1.0
            f.values.append((unit, float(v), 0.5 * 10 ** -_decimals(num.group(0)) * abs(scale)))
        elif e.type == "PERCENT" and num:
            v = float(num.group(0).replace(",", ""))
            before = quote[max(0, e.start - 40):e.start].lower()
            sign = -1 if re.search(r"\b(decreas\w*|declin\w*|down|fell|drop\w*|lower|slipp\w*)\b", before) else \
                1 if re.search(r"\b(increas\w*|grew|up|rose|growth|gain\w*|higher)\b", before + quote[e.end:e.end + 20].lower()) else None
            if sign is not None or re.search(r"\b(up|down)\b", quote[e.end:e.end + 20].lower()):
                if sign is None:
                    sign = -1 if "down" in quote[e.end:e.end + 20].lower() else 1
                f.change = ("PCT", sign * v, 0.5 * 10 ** -_decimals(num.group(0)))
            elif not re.match(r"\s*%?\s*(?:\$|$)", quote[e.end:e.end + 3]) or v != 100:
                f.values.append(("PCT", v, 0.5 * 10 ** -_decimals(num.group(0))))
        elif e.type == "DATE":
            f.dates.append(e.text)
    # what kind of measure
    if STOCK_CUES.search(quote) or STOCK_CUES.search(context[max(0, qpos - 80):qpos + len(quote) + 20] if qpos >= 0 else ""):
        f.measure = "stock_move"
    elif f.dates and re.search(r"(?i)\b(release|launch|coming|delay|out on)\b", quote):
        f.measure = "release_date"
    elif any(u == "UNITS" for u, _, _ in f.values) or (UNITS_SOLD_CUES.search(quote) and not f.metric):
        f.measure = "units_sold"
    elif f.values or f.change:
        f.measure = "amount"
    local = context[max(0, qpos - 80):qpos + len(quote) + 80] if qpos >= 0 else quote
    for name, rx in WINDOW_CUES:
        if rx.search(local):
            f.window = name
            break

    # period: stated in the quote, else in the context, else the document's reported quarter
    ents_local = E.extract_entities(local, matcher)
    for e in ents_q + ents_local:
        if e.type == "FISCAL_PERIOD":
            f.period |= normalise_period(e.text)
            if f.period:
                break
    if not f.period and meta.get("reported_period"):
        f.period = normalise_period(meta["reported_period"])
    return f


def days_between(a: str, b: str) -> int | None:
    try:
        return abs((date.fromisoformat(a[:10]) - date.fromisoformat(b[:10])).days)
    except ValueError:
        return None
