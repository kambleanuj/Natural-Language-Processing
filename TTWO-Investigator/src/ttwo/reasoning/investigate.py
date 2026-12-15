"""Multi-step investigation (section D): decompose -> retrieve per step -> extract -> combine -> ledger.

The output is an EVIDENCE LEDGER, not just an answer: every statement is tagged
  supported    stated in a retrieved passage (with its citation)
  inferred     computed from supported statements (difference, % change, range check, chain)
  conflicting  two supported statements that the contradiction checker calls a contradiction
  missing      a sub-question for which no evidence was found (so the answer is incomplete)
Because each combined answer is computed from several supported statements, removing one of them
turns the inferred answer into "missing": that is the demonstration the brief asks for ("the final
answer depends on the combined evidence and not a single passage").
"""
from __future__ import annotations

import re
from dataclasses import dataclass, field

from ttwo.ingest import entities as E
from ttwo.ingest.relations import sentences
from ttwo.reasoning.decompose import Decomposition, SubQuery, decompose
from ttwo.retrieval.router import normalise_period, normalise_role

K_PER_STEP = 10


@dataclass
class Evidence:
    statement: str
    value: str | None
    value_norm: str | None
    chunk_id: str
    source: str
    published: str
    doc_type: str

    def cite(self) -> str:
        return f"{self.source}, {self.published} ({self.doc_type}) [{self.chunk_id}]"


@dataclass
class StepResult:
    sub: SubQuery
    retrieved: list[str]
    evidence: Evidence | None
    alternatives: list[Evidence] = field(default_factory=list)


_MONTHS = {m: i for i, m in enumerate(["jan", "feb", "mar", "apr", "may", "jun", "jul", "aug", "sep", "oct", "nov", "dec"], 1)}


def _date_of(text: str, end: bool = True):
    """'May 26, 2026' -> date; 'May 2026' -> last (end=True) or first day of the month; ISO dates too."""
    from datetime import date
    import calendar
    t = text.strip().lower().replace(",", "")
    m = re.match(r"(\d{4})-(\d{2})-(\d{2})", t)
    # an impossible date (e.g. "June 31, 2026", found by the test-set verifier evaluation) -> None, not a crash
    if m:
        try:
            return date(int(m.group(1)), int(m.group(2)), int(m.group(3)))
        except ValueError:
            return None
    m = re.match(r"([a-z]{3})[a-z]*\.? (\d{1,2})(?:st|nd|rd|th)? (\d{4})", t)
    if m and m.group(1) in _MONTHS:
        try:
            return date(int(m.group(3)), _MONTHS[m.group(1)], int(m.group(2)))
        except ValueError:
            return None
    m = re.match(r"([a-z]{3})[a-z]*\.? (\d{4})", t)
    if m and m.group(1) in _MONTHS:
        y, mo = int(m.group(2)), _MONTHS[m.group(1)]
        return date(y, mo, calendar.monthrange(y, mo)[1] if end else 1)
    return None


def _num(v: str | None) -> float | None:
    if not v:
        return None
    try:
        return float(v.split()[1])
    except (IndexError, ValueError):
        return None


class Investigator:
    def __init__(self, searcher):
        self.s = searcher
        self.m = searcher.matcher

    # ------------------------------------------------------------------ evidence selection
    _FORECAST = re.compile(r"(?i)\b(predict\w*|project\w*|forecast\w*|could|expect\w*|outlook|guidance|estimat\w*|may|might|anticipat\w*)\b")

    def _sentence_candidates(self, chunk_id: str, subject: str | None, metric: str | None,
                             role_kind: str | None = None, want_q: set | None = None) -> list[Evidence]:
        """Fallback when no extracted fact matches: sentences in the chunk that mention the
        subject/metric and contain a money/units/percent value."""
        c = self.s.by_id[chunk_id]
        out = []
        for s0, s1 in sentences(c["text"]):
            sent = " ".join(c["text"][s0:s1].split())
            ents = E.extract_entities(sent, self.m)
            ids = {e.entity_id for e in ents}
            if subject and subject not in ids:
                continue
            if metric and metric not in ids and subject is None:
                continue
            if want_q:
                # the asked quarter must be named in the sentence or just before it
                near = " ".join(c["text"][max(0, s0 - 250):s1].split())
                if not (want_q & normalise_period(near) or any(
                        re.search(rf"(?i)\b{w} (?:fiscal )?quarter", near) for w in
                        [["first", "second", "third", "fourth"][int(q[1]) - 1] for q in want_q])):
                    continue
            # forecasts only answer guidance sub-questions; guidance sub-questions need a forecast word
            is_forecast = bool(self._FORECAST.search(sent)) and not re.search(
                r"(?i)\b(were|was|came in|achieved|delivered|reported|grew|declined|fell|rose)\b", sent)
            if (role_kind == "guidance") != is_forecast:
                continue
            vals = [e for e in ents if e.type in ("MONEY", "UNITS", "PERCENT")]
            if vals:
                out.append(Evidence(sent[:400], vals[0].text, vals[0].entity_id, chunk_id, c["publisher"], c["published"],
                                    c.get("doc_type") or ""))
        return out

    @staticmethod
    def _keywords(text: str) -> set[str]:
        stop = {"what", "were", "was", "did", "does", "how", "the", "of", "in", "for", "and", "with", "take-two", "take-two's",
                "compare", "give", "which", "this", "that", "from", "between", "grow", "change", "much", "many"}
        return {w for w in re.findall(r"[a-z0-9][a-z0-9\-]+", text.lower()) if w not in stop and len(w) > 2}

    def _pick(self, sub: SubQuery, chunk_ids: list[str]) -> tuple[Evidence | None, list[Evidence]]:
        t = sub.target
        want_period = normalise_period(t.get("period"))
        want_q = {p for p in want_period if p.startswith("Q")}
        kw = self._keywords(sub.text)
        wants_pct = bool(re.search(r"(?i)percent|%|by how much", sub.text))
        cands = []
        for rank, cid in enumerate(chunk_ids):
            c = self.s.by_id[cid]
            fam = c.get("source_family")
            if t.get("source") == "report" and fam not in ("sec", "company_ir"):
                continue
            if t.get("source") == "estimate" and fam in ("sec", "company_ir"):
                continue
            for f in self.s.structured.chunk_facts.get(cid, []):
                if f["relation"] != "metric_value" or (t.get("metric") and f["metric"] != t["metric"]):
                    continue
                if t.get("subject") and f["subject"] != t["subject"]:
                    continue                     # a named game must be the fact's subject (not the company)
                kind_ok = (t.get("kind") == "guidance") == (f["kind"] == "guidance") if t.get("kind") else True
                if not kind_ok or f["kind"] in ("prior", "share", "table_row"):
                    continue
                if t.get("kind") == "actual" and not wants_pct and f["kind"] != "level":
                    continue                     # an actual amount is a level, not a % change
                fp = normalise_period(f.get("period")) or normalise_period(c.get("reported_period"))
                if want_q and not (want_q & fp):
                    continue                     # the asked quarter must match (FY guidance is not Q guidance)
                if want_period and fp and not (want_period <= fp or fp <= want_period or want_q & fp):
                    continue
                vn = E.normalise_value("PERCENT" if "%" in f["value"] else "MONEY", f["value"])
                cands.append((rank, Evidence(f"{f['metric'].split(':')[1].replace('_', ' ')} = {f['value']} ({f['kind']}, {f.get('period')})",
                                             f["value"], vn, cid, c["publisher"], c["published"], c.get("doc_type") or "")))
            if not any(r == rank for r, _ in cands):
                for ev in self._sentence_candidates(cid, t.get("subject"), t.get("metric"), t.get("kind"), want_q):
                    # prefer sentences sharing the sub-question's specific words ("first-day", "sold-in")
                    overlap = len(kw & self._keywords(ev.statement))
                    cands.append((rank + 0.5 + (0 if overlap >= 2 else 20), ev))
        cands.sort(key=lambda x: x[0])
        evs = [e for _, e in cands]
        return (evs[0] if evs else None), evs[1:6]

    # ------------------------------------------------------------------ main
    def run(self, query: str) -> dict:
        d: Decomposition = decompose(query, self.m)
        steps: list[StepResult] = []
        owner = None
        for sub in d.subqueries:
            text = sub.text.replace("{OWNER}", owner or "Take-Two")
            res = self.s.search(text, "auto", K_PER_STEP)
            ids = [r["chunk_id"] for r in res["results"]]
            if sub.role == "owner":
                owner = self._owner(sub.target.get("owned", ""))
                c = self.s.by_id[ids[0]] if ids else None
                ev = Evidence(f"{sub.target.get('owned')} belongs to {owner} (entity list: subsidiary/label of the company)",
                              owner, None, ids[0] if ids else "", c["publisher"] if c else "", c["published"] if c else "",
                              c.get("doc_type") if c else "") if owner else None
                steps.append(StepResult(sub, ids, ev))
                continue
            if sub.role == "role":
                ev = self._role(sub.target.get("role", "CEO"), ids)
                steps.append(StepResult(sub, ids, ev))
                continue
            if sub.role == "history":
                steps.append(StepResult(sub, ids, None, self._history(sub.target.get("subject"))))
                continue
            ev, alt = self._pick(sub, ids)
            steps.append(StepResult(sub, ids, ev, alt))
        return {"query": query, "decomposition": {"pattern": d.pattern, "op": d.op, "reason": d.reason},
                "steps": steps, "ledger": self._combine(d, steps)}

    def _owner(self, owned: str) -> str | None:
        ents = self.m.find(owned)
        if any(e.type in ("LABEL", "STUDIO", "SUBSIDIARY") for e in ents):
            return "Take-Two Interactive Software, Inc."
        return None

    def _role(self, role: str, ids: list[str]) -> Evidence | None:
        want = normalise_role(role)
        for cid in ids:
            for f in self.s.structured.chunk_facts.get(cid, []):
                if f["relation"] == "has_role" and normalise_role(f.get("role") or "") == want:
                    c = self.s.by_id[cid]
                    name = f["subject"].split(":")[1].replace("_", " ").title()
                    return Evidence(f"{name} is {f['role']}", name, None, cid, c["publisher"], c["published"], c.get("doc_type") or "")
        return None

    def _history(self, subject: str | None) -> list[Evidence]:
        """All release-date facts for the subject in the corpus, earliest mention of each date."""
        seen = {}
        for cid, facts in self.s.structured.chunk_facts.items():
            for f in facts:
                if f["relation"] == "release_date" and (subject is None or f["subject"] == subject):
                    c = self.s.by_id[cid]
                    key = f["date"]
                    when = _date_of(key)
                    # a PLANNED release date lies after the publication date; earlier dates in the
                    # same sentence are datelines, announcement dates or other games' launches
                    if when is None or when <= _date_of(c["published"], end=False):
                        continue
                    if key not in seen or c["published"] < seen[key].published:
                        seen[key] = Evidence(f"release date {f['date']}", f["date"], None, cid, c["publisher"], c["published"],
                                             c.get("doc_type") or "")
        return sorted(seen.values(), key=lambda e: e.published)

    # ------------------------------------------------------------------ combine
    def _combine(self, d: Decomposition, steps: list[StepResult]) -> list[dict]:
        L = []
        for st in steps:
            if st.evidence:
                L.append({"status": "supported", "statement": st.evidence.statement, "for": st.sub.text, "cite": st.evidence.cite()})
            elif st.sub.role != "history":
                L.append({"status": "missing", "statement": f"no evidence found for: {st.sub.text}", "for": st.sub.text})
        # both sides of a comparison must have the same unit (units vs units, USD vs USD): if not,
        # use the second step's best alternative with the first step's unit
        if d.op in ("change", "difference", "compare") and len(steps) == 2 and all(st.evidence for st in steps):
            u0 = (steps[0].evidence.value_norm or " ").split()[0]
            if (steps[1].evidence.value_norm or " ").split()[0] != u0:
                same = [e for e in steps[1].alternatives if (e.value_norm or " ").split()[0] == u0]
                if same:
                    steps[1].evidence = same[0]
                    L[1] = {"status": "supported", "statement": same[0].statement, "for": steps[1].sub.text, "cite": same[0].cite()}
                else:
                    L.append({"status": "missing", "statement": f"no {u0} figure found for: {steps[1].sub.text}"})
                    return L
        vals = [_num(st.evidence.value_norm) if st.evidence else None for st in steps]
        if d.op in ("change", "difference", "compare") and len(vals) == 2 and None not in vals:
            a, b = vals
            if d.op == "change":
                L.append({"status": "inferred", "statement": f"change from {a:,.0f} to {b:,.0f}: {b - a:+,.0f} ({(b / a - 1) * 100:+.1f}%)"
                          if a else "change cannot be computed (zero base)"})
            elif d.op == "difference":
                L.append({"status": "inferred", "statement": f"difference: {a - b:+,.0f} ({a / b:.2f}x)" if b else "difference undefined"})
            else:
                L.append({"status": "inferred", "statement": f"ratio first/second: {a / b:.2f}x" if b else "ratio undefined"})
        elif d.op == "compare_to_range" and steps[0].evidence and steps[1].evidence:
            actual = vals[0]
            g = steps[1]
            gvals = [_num(g.evidence.value_norm)] + [_num(x.value_norm) for x in g.alternatives if x.chunk_id == g.evidence.chunk_id]
            gvals = sorted({v for v in gvals if v})
            if gvals and gvals[-1] >= 1e6:
                # "$1.62 to $1.67 billion": the first number carries no scale; both ends share it
                scale = 1e9 if gvals[-1] >= 1e9 else 1e6
                gvals = sorted({v * scale if v < 1e4 else v for v in gvals})
            if actual is not None and gvals:
                lo, hi = gvals[0], gvals[-1]
                verdict = "within" if lo <= actual <= hi else "below" if actual < lo else "above"
                L.append({"status": "inferred", "statement": f"actual {actual:,.0f} is {verdict} the guidance range {lo:,.0f}-{hi:,.0f}"})
        elif d.op == "chain" and all(st.evidence for st in steps):
            L.append({"status": "inferred", "statement": f"answer by chaining: {steps[-1].evidence.value} ({steps[0].evidence.value})"})
        elif d.op == "timeline" and steps and steps[0].alternatives:
            for ev in steps[0].alternatives:
                L.append({"status": "supported", "statement": f"{ev.published}: {ev.statement}", "cite": ev.cite()})
            dates = list(dict.fromkeys(ev.value for ev in steps[0].alternatives))
            L.append({"status": "inferred", "statement": f"{len(dates)} different dates mentioned over time: {', '.join(dates[:8])}"})
        if d.op != "none" and not any(x["status"] == "inferred" for x in L) and not any(x["status"] == "missing" for x in L):
            L.append({"status": "missing", "statement": "evidence found, but the parts could not be combined automatically"})
        return L


def format_ledger(res: dict) -> str:
    out = [f"Q: {res['query']}", f"plan: {res['decomposition']['pattern']} ({res['decomposition']['reason']})"]
    for st in res["steps"]:
        out.append(f"  step [{st.sub.role}] {st.sub.text}")
    for x in res["ledger"]:
        out.append(f"  {x['status'].upper():<11} {x['statement'][:150]}" + (f"\n{'':15}<- {x['cite']}" if x.get("cite") else ""))
    return "\n".join(out)
