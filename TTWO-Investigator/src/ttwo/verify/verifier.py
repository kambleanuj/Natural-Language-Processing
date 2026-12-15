"""Claim verification (section F): check every sentence of a generated answer against evidence.

Independent of the generator: no LLM is asked whether its own answer is right (the brief says
that alone is not sufficient). Three checks per claim, against the passages the claim CITES
(or all passages if it cites none):
  1. numbers   every money / percent / unit / date value in the claim must occur in the evidence
               (rounding tolerance; a range "$8.0 to $8.2 billion" gives the first number the
               second one's scale; values computed by the ledger are also allowed);
  2. entities  every named game, company, person, platform and metric in the claim must occur in
               the evidence (catches a swapped game or a wrong metric name);
  3. NLI       the best-matching evidence sentences must entail the claim (cross-encoder).
Labels: supported / unsupported / contradicted (a number disagrees AND NLI says contradiction).
"""
from __future__ import annotations

import re
from dataclasses import dataclass, field

from ttwo.ingest import entities as E
from ttwo.ingest.relations import sentences
from ttwo.reasoning.investigate import _date_of

ENTITY_TYPES = {"GAME", "ORG", "PERSON", "LABEL", "STUDIO", "PLATFORM", "METRIC"}
_CITE = re.compile(r"\s*\[\d+\]")


@dataclass
class ClaimCheck:
    claim: str
    label: str
    numbers_ok: bool
    missing_numbers: list[str] = field(default_factory=list)
    missing_entities: list[str] = field(default_factory=list)
    entailment: float = 0.0
    contradiction: float = 0.0
    evidence_used: list[int] = field(default_factory=list)


def split_claims(answer: str) -> list[tuple[str, list[int]]]:
    """Sentences of the answer with the passage numbers each one cites."""
    out = []
    for s0, s1 in sentences(answer):
        sent = answer[s0:s1].strip()
        cites = [int(n) for n in re.findall(r"\[(\d+)\]", sent)]
        text = _CITE.sub("", sent).strip()
        if len(re.findall(r"[A-Za-z]", text)) >= 8:
            out.append((text, cites))
    return out


def _values(text: str) -> list[tuple[str, float | str]]:
    vals = []
    for e in E.find_values(text):
        if e.type in ("MONEY", "UNITS", "PERCENT"):
            try:
                unit, v = e.entity_id.split()
                vals.append((unit, float(v)))
            except ValueError:
                pass
        elif e.type == "DATE":
            d = _date_of(e.text)
            if d:
                vals.append(("DATE", d.isoformat() if re.search(r"\d{1,2},? \d{4}|\d{4}-\d\d-\d\d", e.text) else d.isoformat()[:7]))
    return vals


_Q_WORDS = {"first": "Q1", "second": "Q2", "third": "Q3", "fourth": "Q4"}


def all_periods(text: str) -> set[str]:
    """Every fiscal quarter / fiscal year mentioned: {"Q2", "FY2027", ...}."""
    out = set()
    for m in re.finditer(r"(?i)\bq([1-4])\b|\b(first|second|third|fourth)\b[\w\s]{0,20}?quarter", text):
        out.add(f"Q{m.group(1)}" if m.group(1) else _Q_WORDS[m.group(2).lower()])
    for m in re.finditer(r"(?i)\b(?:fy|fiscal(?: year)?)\s*'?(\d{2,4})\b", text):
        y = int(m.group(1))
        out.add(f"FY{2000 + y if y < 100 else y}")
    return out


def _evidence_numbers(text: str) -> tuple[list[tuple[str, float | str]], list[float]]:
    vals = _values(text)
    # "$8.0 to $8.2 billion": the first number inherits the scale of the second
    for m in re.finditer(r"\$\s?(\d+(?:\.\d+)?)\s*(?:to|-|–)\s*\$?\s?(\d+(?:\.\d+)?)\s*(billion|million)", text, re.I):
        scale = 1e9 if m.group(3).lower() == "billion" else 1e6
        vals.append(("USD", float(m.group(1)) * scale))
    raw = [float(x.replace(",", "")) for x in re.findall(r"\d[\d,]*(?:\.\d+)?", text)]
    return vals, raw


def _match(v: tuple[str, float | str], ev_vals, ev_raw, computed_text: str) -> bool:
    unit, x = v
    if unit == "DATE":
        return any(u == "DATE" and (y == x or str(y).startswith(str(x)) or str(x).startswith(str(y))) for u, y in ev_vals)
    tol = max(abs(x) * 0.006, 0.05 if unit == "PCT" else 0)
    if any(u == unit and abs(float(y) - x) <= max(tol, 0.5 if unit == "PCT" else tol) for u, y in ev_vals):
        return True
    if unit in ("USD", "UNITS") and any(abs(r * s - x) <= tol for r in ev_raw for s in (1e9, 1e6, 1)):
        return True          # table numbers "in millions" or unscaled range ends
    if unit == "PCT" and any(abs(r - x) <= 0.5 for r in ev_raw):
        return True
    nums = [float(n.replace(",", "")) for n in re.findall(r"\d[\d,]*(?:\.\d+)?", computed_text)]
    return any(abs(n - x) <= max(tol, 0.051) or (x > 1e5 and any(abs(n * s - x) <= tol for s in (1e9, 1e6))) for n in nums)


class Verifier:
    def __init__(self, matcher: E.GazetteerMatcher, nli):
        self.m, self.nli = matcher, nli

    @staticmethod
    def evidence_text(p: dict) -> str:
        """Passage text plus its metadata line (title, reported quarter, date), which often holds
        the fiscal year that the passage text itself leaves out."""
        head = f"{p.get('title', '')}. Reported period: {p.get('reported_period') or 'n/a'}. Published {p.get('published', '')}."
        return head + "\n" + p["text"]

    def check_claim(self, claim: str, evidence_texts: list[str], computed: list[str] | None = None) -> ClaimCheck:
        ev_all = " ".join(evidence_texts)
        ev_vals, ev_raw = _evidence_numbers(ev_all)
        cvals = _values(claim)
        missing = [f"{u} {x}" for u, x in cvals if not _match((u, x), ev_vals, ev_raw, " ".join(computed or []))]
        # bare numbers without a unit ("first 29 hours", "nearly 282 million") must also occur in the
        # evidence or the computed values; years and codes (10-Q, Q2, FY2027, 2K) are skipped
        typed = {m.group(0) for e in E.find_values(claim) for m in re.finditer(r"\d[\d,]*(?:\.\d+)?", e.text)}
        comp_nums = [float(n.replace(",", "")) for n in re.findall(r"\d[\d,]*(?:\.\d+)?", " ".join(computed or []))]
        for m in re.finditer(r"(?<![\w.$-])(\d[\d,]*(?:\.\d+)?)(?![\w%-])", claim):
            tok = m.group(1)
            if tok in typed or re.fullmatch(r"(19|20)\d\d", tok):
                continue
            x = float(tok.replace(",", ""))
            if not any(abs(r - x) <= max(0.006 * abs(x), 0.051) for r in ev_raw + comp_nums):
                missing.append(f"number {tok}")
        ev_ids = {e.entity_id for e in self.m.find(ev_all)}
        miss_ent = [e.text for e in self.m.find(claim) if e.type in ENTITY_TYPES and e.entity_id not in ev_ids
                    and e.entity_id != "org:take_two_interactive_software_inc"]
        # NLI against the evidence sentences that share the most words with the claim
        cw = set(re.findall(r"[a-z0-9]+", claim.lower()))
        sents = []
        for t in evidence_texts:
            for s0, s1 in sentences(t):
                s = " ".join(t[s0:s1].split())
                if 20 <= len(s) <= 600:
                    sents.append((len(cw & set(re.findall(r"[a-z0-9]+", s.lower()))), s))
        top = [s for _, s in sorted(sents, key=lambda x: -x[0])[:5]]
        ent = con = 0.0
        if top and self.nli is not None:
            sc = self.nli.probs(top, [claim] * len(top))
            ci, ei = self.nli.labels.index("contradiction"), self.nli.labels.index("entailment")
            ent, con = float(sc[:, ei].max()), float(sc[:, ci].max())
        cp, ep = all_periods(claim), all_periods(ev_all)
        missing_periods = sorted(p for p in cp if p not in ep)
        if missing and con >= 0.5:
            label = "contradicted"
        elif missing or miss_ent or missing_periods:
            label = "unsupported"
        elif con >= 0.5 and ent < 0.5:
            label = "unsupported"          # e.g. "rose" where the evidence says "decreased"
        elif cvals or ent >= 0.5:
            # numeric claim: every number, entity and period confirmed and NLI sees no conflict.
            # (NLI alone is too strict here: "Fiscal second quarter Net Bookings were $1.60 billion"
            # does not entail "... second quarter of fiscal 2027 ..." because the year is in the title.)
            label = "supported"
        else:
            label = "unsupported"
        return ClaimCheck(claim, label, not missing, missing + [f"period {p}" for p in missing_periods], miss_ent,
                          round(ent, 3), round(con, 3))

    def check_answer(self, answer: str, passages: list[dict], computed: list[str] | None = None) -> dict:
        checks = []
        for text, cites in split_claims(answer):
            idx = [c for c in cites if 1 <= c <= len(passages)] or list(range(1, len(passages) + 1))
            chk = self.check_claim(text, [self.evidence_text(passages[i - 1]) for i in idx], computed)
            chk.evidence_used = idx
            if cites and chk.label != "supported":
                # cited the wrong passage? check all passages to tell "wrong citation" from "unsupported"
                alt = self.check_claim(text, [self.evidence_text(p) for p in passages], computed)
                if alt.label == "supported":
                    chk.label = "supported_wrong_citation"
            checks.append(chk)
        n = len(checks)
        sup = sum(c.label.startswith("supported") for c in checks)
        return {"claims": checks, "n_claims": n, "n_supported": sup,
                "verdict": "pass" if n and sup == n else ("no_claims" if n == 0 else "fail")}
