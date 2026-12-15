"""Query decomposition (section D): split a complex question into sub-questions + a combine step.

Why: "Did Q2 FY2027 Net Bookings meet the guidance given in August?" needs TWO pieces of evidence
from TWO documents (the actual figure in the November release, the guidance in the August
report). One retrieval call ranks passages by similarity to the whole question and usually
returns only one side. Asking each part separately retrieves both, and the answer is computed
from the combination.

Patterns (rule-based, explainable; each returns sub-questions with a ROLE and a combine op):
  guidance_check   "meet / beat / miss / within guidance"      -> actual + guidance  -> compare_to_range
  two_periods      two periods or two dates in the question    -> one per period     -> change
  outlook_vs_final "outlook ... versus/final/actual"           -> outlook + actual   -> change
  source_gap       company figure vs estimate/analysts         -> company + estimate -> difference
  two_entities     two different games / companies            -> one per entity     -> compare
  owner_chain      "... of the company that owns X"            -> owner of X, then role of owner -> chain
  timeline         how a date/figure changed over time         -> fact history       -> timeline
  conflicts        do sources agree / which is right           -> all claims         -> conflicts
  single           everything else                             -> the question itself
"""
from __future__ import annotations

import re
from dataclasses import dataclass, field

from ttwo.ingest import entities as E
from ttwo.retrieval.temporal import parse_query_time


@dataclass
class SubQuery:
    text: str
    role: str                          # actual / guidance / company / estimate / side / owner / role / history / claims
    target: dict = field(default_factory=dict)   # metric, period, subject, relation hints


@dataclass
class Decomposition:
    pattern: str
    op: str
    subqueries: list[SubQuery]
    reason: str


_MONTH = r"(?:January|February|March|April|May|June|July|August|September|October|November|December)"
_PERIOD_RX = re.compile(rf"\bQ[1-4]\s*(?:FY|fiscal(?: year)?)?\s*'?\d{{2,4}}\b|\b(?:first|second|third|fourth) quarter of (?:fiscal )?(?:year )?\d{{4}}\b|"
                        rf"\b{_MONTH} \d{{4}}\b|\bfiscal(?: year)? \d{{4}}\b", re.I)


def decompose(query: str, matcher: E.GazetteerMatcher) -> Decomposition:
    q = query.strip()
    ql = q.lower()
    ents = matcher.find(q)
    metrics = [e for e in ents if e.type == "METRIC"]
    games = list(dict.fromkeys(e.entity_id for e in ents if e.type == "GAME"))
    metric_txt = metrics[0].text if metrics else ""
    metric_id = metrics[0].entity_id if metrics else None
    periods = [m.group(0) for m in _PERIOD_RX.finditer(q)]
    t = parse_query_time(q)
    subject = (games[0] if games else None)

    if re.search(r"\b(meet|met|beat|miss\w*|within|inside|above|below)\b.*\b(guidance|outlook|forecast|range)\b|"
                 r"\b(guidance|outlook)\b.*\b(meet|met|beat|miss\w*)\b", ql) and metric_id:
        per = next((p for p in periods if re.match(r"(?i)q[1-4]|first|second|third|fourth", p)), periods[0] if periods else "")
        return Decomposition("guidance_check", "compare_to_range", [
            SubQuery(f"What were Take-Two's {metric_txt} in {per}?", "actual", {"metric": metric_id, "period": per, "kind": "actual"}),
            SubQuery(f"What {metric_txt} guidance did Take-Two give for {per}?", "guidance", {"metric": metric_id, "period": per, "kind": "guidance"}),
        ], "the question compares an actual figure with earlier guidance")
    if re.search(r"\b(outlook|guidance|forecast)\b", ql) and re.search(r"\b(versus|vs\.?|final|actual|result)\b", ql):
        # Take-Two's outlook is given in Net Bookings; use that when no metric is named
        metric_txt, metric_id = (metric_txt, metric_id) if metric_id else ("Net Bookings", "metric:net_bookings")
        per = next((p for p in periods if re.search(r"(?i)fiscal", p)), periods[0] if periods else "")
        return Decomposition("outlook_vs_final", "change", [
            SubQuery(f"What {metric_txt} outlook did Take-Two give for {per}?", "guidance", {"metric": metric_id, "period": per, "kind": "guidance"}),
            SubQuery(f"What were Take-Two's actual {metric_txt} for {per}?", "actual", {"metric": metric_id, "period": per, "kind": "actual"}),
        ], "the question compares an outlook with the final result")
    if re.search(r"\b(gap|differ\w*|compare\w*|versus|vs\.?)\b", ql) and re.search(r"(?i)\b(sensor tower|circana|analysts?|estimate\w*|consensus)\b", ql):
        src = re.search(r"(?i)\b(sensor tower|circana|analysts?|consensus)\b", q)
        what = q.rstrip("?")
        return Decomposition("source_gap", "difference", [
            SubQuery(f"{what} according to Take-Two", "company", {"subject": subject, "source": "report"}),
            SubQuery(f"{what} estimate by {src.group(1) if src else 'analysts'}", "estimate", {"subject": subject, "source": "estimate"}),
        ], "the question compares a company figure with a third-party estimate")
    if len(periods) >= 2 or re.search(r"\bfrom .+ to .+\b|\bbetween .+ and .+\b", ql) and len(periods) >= 2:
        base = re.sub(_PERIOD_RX, "{P}", q)
        base = re.sub(r"\b(from|between)\s*\{P\}\s*(to|and)\s*\{P\}", "in {P}", base)
        if "{P}" not in base:
            base = q.rstrip("?") + " in {P}?"
        return Decomposition("two_periods", "change", [
            SubQuery(base.replace("{P}", p, 1).replace("{P}", ""), "side", {"metric": metric_id, "period": p, "subject": subject})
            for p in periods[:2]
        ], f"the question spans two periods: {periods[:2]}")
    if len(games) >= 2:
        game_ents = []
        for e in ents:
            if e.type == "GAME" and e.entity_id not in [g.entity_id for g in game_ents]:
                game_ents.append(e)
        subs = []
        for keep in game_ents[:2]:
            # remove the OTHER game's mention by its character span (plain string replacement
            # breaks overlapping names: removing "GTA V" from "GTA VI's" leaves "I's")
            other = next(e for e in game_ents[:2] if e is not keep)
            end = other.end + (2 if q[other.end:other.end + 2] in ("'s", "’s") else 0)
            text = q[:other.start] + q[end:]
            text = re.sub(r"\b(with|or|and|versus|vs\.?)\s*(?=[?,]|$)", "", text)
            text = re.sub(r",\s*(or|and)\s+", ", ", text)
            text = re.sub(r"\s+([?,])", r"\1", re.sub(r"\s+", " ", text)).strip()
            subs.append(SubQuery(text, "side", {"subject": keep.entity_id}))
        return Decomposition("two_entities", "compare", subs, f"the question compares two entities: {games[:2]}")
    m = re.search(r"\b(?:of|at) the (?:company|parent|firm|group) that owns ([^?]+)", q, re.I)
    if m:
        role = re.search(r"(?i)\b(chairman and ceo|ceo|cfo|president|chief executive officer|chief financial officer|chairman)\b", q)
        return Decomposition("owner_chain", "chain", [
            SubQuery(f"Which company owns {m.group(1).strip()}?", "owner", {"owned": m.group(1).strip()}),
            SubQuery(f"Who is the {role.group(1) if role else 'CEO'} of {{OWNER}}?", "role", {"role": role.group(1) if role else "CEO"}),
        ], "the question needs the owner first, then a person at the owner")
    if t.timeline and (games or metric_id):
        return Decomposition("timeline", "timeline", [SubQuery(q, "history", {"subject": subject, "metric": metric_id})],
                             "the question asks how something changed over time")
    opposite = r"(fall|fell|rise|rose|grow|grew|shrink|shrank|beat|miss|up|down|increase|decrease|gain|lose)"
    if re.search(r"\b(agree|conflict\w*|contradict\w*|which is (?:right|correct)|or \$?\d)", ql) or \
            re.search(rf"\b{opposite}\b or \b{opposite}\b", ql):
        return Decomposition("conflicts", "conflicts", [SubQuery(q, "claims", {"subject": subject, "metric": metric_id})],
                             "the question asks whether sources agree")
    return Decomposition("single", "none", [SubQuery(q, "single", {})], "no multi-part pattern found")
