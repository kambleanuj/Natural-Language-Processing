"""Answer generation grounded in retrieved evidence (section F, first half).

The LLM gets ONLY numbered evidence passages (plus the ledger's computed values) and must cite
[n] after every factual sentence, or say that the evidence is insufficient. It is told that
"Net Bookings", "GAAP net revenue" and "retail sales" are different measures, because the model
on its own mixes them up (seen in the first test: its own definition of net bookings was wrong).
Grounding instructions alone do not guarantee faithfulness; that is what the verifier checks.
"""
from __future__ import annotations

import re

SYSTEM = (
    "You answer questions about Take-Two Interactive using ONLY the numbered evidence passages given. "
    "Rules: (1) every sentence that states a fact must end with the passage number(s) in brackets, e.g. [2] or [1][3]; "
    "(2) never add facts, numbers or dates that are not in the passages; (3) if the passages do not contain the answer, "
    "reply exactly: INSUFFICIENT EVIDENCE: <what is missing>; (4) keep metrics apart: Net Bookings, GAAP net revenue and "
    "day-one retail sales are different measures; fiscal year ends March 31 (Q2 FY2027 = July-September 2026); "
    "(5) if passages disagree, say so and name both sources; (6) at most 5 sentences."
)


def format_passages(passages: list[dict], max_chars: int | None = None) -> str:
    """Full passages by default. A first version cut every passage at 700 characters, so the model
    saw only ~half of a 200-word chunk and ~a quarter of a 400-word chunk (found 2026-12-12 in G4)."""
    out = []
    for i, p in enumerate(passages, 1):
        text = " ".join(p["text"].split())
        text = text[:max_chars] if max_chars else text
        out.append(f"[{i}] ({p['publisher']}, {p['published']}, {p.get('doc_type') or ''}) {text}")
    return "\n".join(out)


def recency_note(question: str, passages: list[dict]) -> str:
    """"Newest source wins" (added 2026-12-14 after a laptop demo, see docs/Recency_fix_results.md).

    Failure it fixes: "when was gta 6 released" has no date, so retrieval does not filter by time and
    returned four May 2025 news passages ("now coming May 26, 2026") and one Nov 2026 passage (day-one
    sales). The writer copied the majority date and TriGate accepted it, because each claim IS stated in
    the passage it cites: supported, but superseded by newer documents.
    Fix: when the question names no period (or asks for the latest state, or for a change over time),
    tell the writer the passages' dates from newest to oldest and that a newer statement replaces an
    older one. Passage numbers are NOT reordered, so citations keep pointing at the same passages.
    Questions that name a period ("reported on May 2, 2025", "Q2 FY2027") get no note: there the older
    document is the right one.
    """
    from ttwo.retrieval.temporal import parse_query_time
    t = parse_query_time(question)
    if not (t.empty() or t.latest or t.timeline):
        return ""
    dated = [(p.get("published") or "")[:10] for p in passages]
    if len({d for d in dated if d}) < 2:
        return ""
    order = sorted((d, i) for i, d in enumerate(dated, 1) if d)[::-1]
    listing = ", ".join(f"[{i}] {d}" for d, i in order)
    if t.timeline:
        rule = ("Describe how the information changed in date order, and say which statement is the most "
                "recent one.")
    else:
        rule = ("If passages from different dates give different values for the same thing (for example a "
                "planned date, a forecast, a status or an owner), the NEWEST passage gives the current value: "
                "answer with it, and mention an older value only as earlier information that was replaced, "
                "citing both.")
    return f"\nPassage dates, newest first: {listing}.\n{rule}\n"


def build_prompt(question: str, passages: list[dict], computed: list[str] | None = None,
                 recency: bool = True) -> str:
    calc = ""
    if computed:
        calc = "\nComputed from the passages (you may use these; cite the passages they come from):\n" + \
               "\n".join(f"- {c}" for c in computed)
    note = recency_note(question, passages) if recency else ""
    return f"Evidence passages:\n{format_passages(passages)}\n{calc}{note}\nQuestion: {question}\nAnswer:"


RECENCY = True   # module switch for the ablation (experiments/recency_eval.py); TTWO_NO_RECENCY=1 turns it off


def generate_answer(llm, question: str, passages: list[dict], computed: list[str] | None = None) -> dict:
    import os
    on = RECENCY and os.environ.get("TTWO_NO_RECENCY") != "1"
    r = llm.generate(build_prompt(question, passages, computed, recency=on), system=SYSTEM)
    text = r["text"]
    r["insufficient"] = text.upper().startswith("INSUFFICIENT EVIDENCE")
    r["citations"] = sorted({int(n) for n in re.findall(r"\[(\d+)\]", text)})
    return r
