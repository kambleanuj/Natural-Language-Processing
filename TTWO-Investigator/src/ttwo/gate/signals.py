"""TriGate step 1-2: split a draft answer into claims and collect independent clues for each.

Differences from the old verifier (kept unchanged in ttwo.verify.verifier):
  * short answers ("$3.79 billion [1]") are checked. The old splitter dropped every sentence with fewer than
    8 letters, so such answers counted as "no claims" and were rejected without being looked at;
  * a short claim is read together with the question ("<question> Answer: <claim>") for NLI and self-check;
  * every checker returns a graded number, not a verdict. The decision is made later, by a calibrated model.
The LLM self-check is "factored" (Chain-of-Verification): the claim is judged against the evidence in a fresh
prompt that does not say who wrote it.
"""
from __future__ import annotations

import math
import re

from ttwo.ingest import entities as E
from ttwo.ingest.relations import sentences
from ttwo.gate.grading import parse_values, words
from ttwo.generation.answer import format_passages
from ttwo.retrieval.router import normalise_period
from ttwo.verify.verifier import Verifier, _values, all_periods

_CITE = re.compile(r"\s*\[\d+(?:\s*,\s*\d+)*\]")
MAX_CLAIMS = 5
CLAIM_FEATURES = ["rule_ok", "n_missing_num", "n_missing_ent", "n_missing_per", "entail", "contra", "self_yes", "has_value", "overlap"]
ANSWER_FEATURES = ["core_rule_ok", "rule_frac", "core_missing", "core_entail", "core_contra", "core_self", "min_self", "ans_self", "suff_self",
                   "period_ok", "asked_period", "period_clash", "metric_ok", "name_cover", "fact_agree", "fact_disagree", "top_score", "top_margin",
                   "bm25_top1", "q_cover", "n_claims", "has_value", "hedge"]


def logit(p: float) -> float:
    p = min(max(p, 1e-4), 1 - 1e-4)
    return math.log(p / (1 - p))


def is_insufficient(text: str) -> bool:
    return text.strip().upper().startswith("INSUFFICIENT EVIDENCE")


def split_units(answer: str) -> list[tuple[str, list[int]]]:
    """All statements of the answer, short ones included, with their citations."""
    out = []
    for a, b in sentences(answer):
        s = answer[a:b].strip()
        cites = [int(n) for g in re.findall(r"\[([\d,\s]+)\]", s) for n in re.findall(r"\d+", g)]
        t = _CITE.sub("", s).strip(" \n*-•")
        if not re.search(r"[A-Za-z0-9]{1,}", t) or "INSUFFICIENT EVIDENCE" in t.upper():
            continue
        out.append((t, cites))
    return out


def with_question(claim: str, question: str) -> str:
    return f"{question} Answer: {claim}" if len(claim.split()) < 6 else claim


def claim_signals(ver: Verifier, llm, question: str, claim: str, cites: list[int], passages: list[dict], self_check: bool = True) -> dict:
    idx = [c for c in cites if 1 <= c <= len(passages)] or list(range(1, len(passages) + 1))
    best = None
    for use in ([idx] if len(idx) == len(passages) else [idx, list(range(1, len(passages) + 1))]):
        ev = [ver.evidence_text(passages[i - 1]) for i in use]
        c = ver.check_claim(claim, ev)
        if best is None or (not best[0].label.startswith("supported") and c.label.startswith("supported")):
            best = (c, use, ev)
    c, use, ev = best
    ctx = with_question(claim, question)
    ent, con = c.entailment, c.contradiction
    if ctx != claim and ver.nli is not None:
        c2 = ver.check_claim(ctx, ev)
        ent, con = max(ent, c2.entailment), min(con, c2.contradiction)
    # a short claim has no NLI-friendly sentence: accept it by rule when its values/names are all found
    rule = c.label.startswith("supported") or (ctx != claim and not c.missing_numbers and not c.missing_entities and
                                               (bool(_values(claim)) or words(claim) <= words(" ".join(ev))))
    p = llm.p_yes(f"Evidence passages:\n{format_passages([passages[i - 1] for i in use])}\n\nClaim: {ctx}\n\n"
                  "Is the claim fully supported by the evidence? Answer with exactly one word: YES or NO.")[0] if self_check else 0.5
    cw, ew = words(claim), words(" ".join(ev))
    per = [m for m in c.missing_numbers if m.startswith("period")]
    return {"claim": claim, "cites": use, "rule_ok": int(rule), "n_missing_num": min(len(c.missing_numbers) - len(per), 3),
            "n_missing_ent": min(len(c.missing_entities), 3), "n_missing_per": min(len(per), 2), "entail": ent, "contra": con,
            "self_yes": logit(p), "has_value": int(bool(parse_values(claim))), "overlap": len(cw & ew) / len(cw) if cw else 1.0,
            "old_label": c.label}


def _names(q: str) -> set[str]:
    toks = re.findall(r"(?<![.?!] )(?<!^)\b[A-Z][A-Za-z0-9&-]{2,}", q)
    skip = {"Take-Two", "GAAP", "Net", "Bookings", "Fiscal", "January", "February", "March", "April", "June", "July", "August", "September",
            "October", "November", "December", "Interactive"}
    return {t.lower() for t in toks if t not in skip and not re.fullmatch(r"(FY|Q)\d+", t)}


def answer_signals(searcher, ver: Verifier, llm, question: str, answer: str, search: dict, passages: list[dict]) -> dict:
    """Features of one draft (one stage). `search` is the router result the passages came from."""
    units = split_units(answer)[:MAX_CLAIMS]
    claims = [claim_signals(ver, llm, question, t, c, passages) for t, c in units]
    ev_head = f"Evidence passages:\n{format_passages(passages)}\n\n"
    clean = _CITE.sub("", answer).strip()[:700]
    ans = llm.p_yes(ev_head + f"Question: {question}\nProposed answer: {clean}\n\nDoes the evidence state this answer for exactly the company, "
                    "measure and period asked in the question? Answer with exactly one word: YES or NO.")[0]
    suff = llm.p_yes(ev_head + f"Question: {question}\n\nDo these passages contain the exact answer to the question, for the company, measure "
                     "and period asked? Answer with exactly one word: YES or NO.")[0]
    core = claims[0] if claims else None
    ev_core = " ".join(ver.evidence_text(passages[i - 1]) for i in (core["cites"] if core else range(1, len(passages) + 1)))
    qp, ep = all_periods(question) | normalise_period(question), all_periods(ev_core) | normalise_period(ev_core)
    cp = all_periods(core["claim"]) if core else set()
    qm = {e.entity_id for e in ver.m.find(question) if e.type == "METRIC"}
    em = {e.entity_id for e in ver.m.find(ev_core) if e.type == "METRIC"}
    names, low = _names(question), ev_core.lower()
    # fact-table agreement: rows of the passages with the asked measure and period
    agree = disagree = 0
    vals = parse_values(core["claim"]) if core else []
    if qm and qp and vals:
        for p in passages:
            for f in searcher.structured.chunk_facts.get(p["chunk_id"], []):
                if f["relation"] == "metric_value" and f["metric"] in qm and f["kind"] in ("level", "change_up", "change_down") \
                        and qp <= (normalise_period(f.get("period")) | normalise_period(p.get("reported_period"))):
                    fv = parse_values(f["value"])
                    if fv and fv[0]["kind"] == vals[0]["kind"]:
                        same = abs(fv[0]["value"] - vals[0]["value"]) <= 0.006 * max(fv[0]["value"], 1e-9)
                        agree, disagree = agree or int(same), disagree or int(not same)
    sc = [r["score"] for r in search["results"]] or [0.0]
    qw = words(question)
    return {"claims": claims,
            "core_rule_ok": core["rule_ok"] if core else 0, "rule_frac": sum(c["rule_ok"] for c in claims) / len(claims) if claims else 0,
            "core_missing": core["n_missing_num"] + core["n_missing_ent"] + core["n_missing_per"] if core else 3,
            "core_entail": core["entail"] if core else 0, "core_contra": core["contra"] if core else 0,
            "core_self": core["self_yes"] if core else -5, "min_self": min((c["self_yes"] for c in claims), default=-5),
            "ans_self": logit(ans), "suff_self": logit(suff),
            "period_ok": int(qp <= ep) if qp else 1, "asked_period": int(bool(qp)), "period_clash": int(bool(cp and qp and not cp & qp)),
            "metric_ok": int(qm <= em) if qm else 1, "name_cover": sum(n in low for n in names) / len(names) if names else 1.0,
            "fact_agree": agree, "fact_disagree": int(disagree and not agree),
            "top_score": sc[0] * 100, "top_margin": (sc[0] - sc[min(4, len(sc) - 1)]) * 100,
            "bm25_top1": int(bool(search["results"]) and search["results"][0]["from"].get("bm25") == 1),
            "q_cover": len(qw & words(ev_core)) / len(qw) if qw else 1.0, "n_claims": len(claims),
            "has_value": int(bool(vals)), "hedge": int("INSUFFICIENT EVIDENCE" in answer.upper() or bool(re.search(
                r"(?i)\b(not (?:provided|mentioned|stated|specified|available|contain)|do(?:es)? not (?:contain|provide|state|mention|specify)|no information)\b", answer)))}


def targeted_passages(searcher, question: str, claims: list[dict], passages: list[dict], k: int = 8) -> list[dict]:
    """Stage 2 evidence: search again ONLY for what is weak.
      * each weak claim (rule fails or self-check below 50%) is searched on its own, without its (suspicious) values;
      * the question itself is searched with BM25 alone and with the equal-weight fusion of all retrievers, which bring in
        exact-wording passages the router ranked lower;
      * passages cited by claims that passed are kept.
    Round-robin merge, new passages first, at most k (a larger prompt would exceed the 4,096-token context)."""
    weak = [c for c in claims if not c["rule_ok"] or c["self_yes"] < 0][:2]
    keep = [passages[i - 1] for c in claims if c not in weak for i in c["cites"][:2] if len(c["cites"]) < len(passages)]
    lists = [searcher.search(question, "bm25", 6)["results"], searcher.search(question, "hybrid", 6)["results"]]
    for c in weak:
        t = re.sub(r"\$?\d[\d,.]*\s*(?:%|percent|million|billion)?", " ", c["claim"])
        if len(words(t)) >= 3:
            lists.append(searcher.search(f"{question} {t}", "auto", 6)["results"])
    old = {p["chunk_id"] for p in passages}
    merged, seen = [], set()
    for fresh in (True, False):
        for r in range(6):
            for l in lists:
                if r < len(l) and (l[r]["chunk_id"] not in old) == fresh and l[r]["chunk_id"] not in seen:
                    seen.add(l[r]["chunk_id"]); merged.append(l[r])
    out, ids = [], set()
    for p in keep[:3] + merged[:5] + passages + merged[5:]:
        if p["chunk_id"] not in ids:
            ids.add(p["chunk_id"]); out.append(p)
        if len(out) == k:
            break
    return out


# ---------------------------------------------------------------- clues about WHERE a number stands
# Added after reading the first 75 bank drafts (2026-12-12): the typical error is a real number from the right
# table row but the wrong period column. Numbers, NLI and the LLM self-check all accept it.
MORE_FEATURES = ["col_ok", "col_bad", "cite_period", "row_known", "row_prec", "row_rec"]
STAGE2_FEATURES = ["agree_prev", "disagree_prev", "prev_insufficient"]
_MONTH_Q = {"march": 4, "june": 1, "september": 2, "december": 3}


def asked_period(q: str):
    """(quarter or None, fiscal year, is_balance_date) asked in the question, or None."""
    from ttwo.train.periodtwin_data import parse_period
    m = re.search(r"(?i)(?:as of|on|at)\s+(march|june|september|december)\s+3[01],?\s+(\d{4})", q)
    if m:
        k = _MONTH_Q[m.group(1).lower()]
        return k, int(m.group(2)) + (0 if k == 4 else 1), True
    p = parse_period(q)
    return (*p, False) if p else None


def expected_columns(asked, reported) -> set[int]:
    """Columns (1 = first number after the row label) that hold the asked period in a report on `reported`."""
    q, fy, instant = asked
    rq, rfy = reported
    if rq is None:                                   # 10-K: this year, last year, the year before
        return {rfy - fy + 1} if (q is None or (instant and q == 4)) and 0 <= rfy - fy <= 2 else set()
    if instant:                                      # balance sheet: this quarter end, then last March 31
        return {1} if (q, fy) == (rq, rfy) else {2} if q == 4 and fy == rfy - 1 else set()
    if q == rq and rfy - fy in (0, 1):               # this quarter, same quarter last year
        return {1 + rfy - fy}
    if q is None and rq == 4 and rfy - fy in (0, 1):  # Q4 release: the year follows the two quarter columns
        return {1 + rfy - fy, 3 + rfy - fy}
    return set()


def column_of(text: str, raw: str) -> list[int]:
    """Positions of `raw` inside rows of 2+ numbers ("Goodwill 1,060.2 1,057.3" -> 1,060.2 is 1)."""
    out = []
    num = r"[$(\s]*\d[\d,]*(?:\.\d+)?[)%\s]*"
    for m in re.finditer(rf"(?<![\d.,]){re.escape(raw)}(?![\d]|,\d|\.\d)", text):
        before = re.search(rf"((?:{num})*)[$(\s]*$", text[max(0, m.start() - 120):m.start()]).group(1)
        after = re.match(rf"[)%\s]*{num}", text[m.end():m.end() + 40])
        k = len(re.findall(r"\d[\d,]*(?:\.\d+)?", before))
        if k or after:
            out.append(k + 1)
    return out


def row_label(text: str, raw: str) -> list[set[str]]:
    """Words of the row label in front of `raw` ("Total liabilities and stockholders' equity 9,370.7")."""
    out = []
    for m in re.finditer(rf"(?<![\d.,]){re.escape(raw)}(?![\d]|,\d|\.\d)", text):
        b = re.sub(r"[$()\s\d,.%—-]+$", "", text[max(0, m.start() - 160):m.start()])
        lab = re.split(r"\d|\n|[.;:]", b)[-1]
        w = words(lab)
        if 1 <= len(w) <= 12 and column_of(text, raw):
            out.append(w)
    return out


_NOT_MEASURE = words("take-two take-two's interactive what much did does can you tell me report reported company fiscal year quarter first second third fourth "
                     "three months ended march june september december total")


def first_value(answer: str, question: str):
    asked = {v["raw"] for v in parse_values(question)}
    return next((v for v in parse_values(answer) if v["raw"] not in asked), None)


def position_signals(question: str, stage: dict, passages: list[dict], prev: dict | None = None) -> dict:
    from ttwo.train.periodtwin_data import chunk_period
    out = dict.fromkeys(MORE_FEATURES + STAGE2_FEATURES, 0)
    claims = (stage.get("features") or {}).get("claims") or []
    if not claims:
        return out
    asked, v = asked_period(question), first_value(claims[0]["claim"], question)
    cited = [passages[i - 1] for i in claims[0]["cites"] if i <= len(passages)]
    if asked:
        out["cite_period"] = int(any((p := chunk_period(c)) and (p == asked[:2] or p[1] == asked[1] and asked[0] is None) for c in cited))
        if v:
            ok = bad = False
            for c in cited:
                cols, p = column_of(c["text"], v["raw"]), chunk_period(c)
                if cols and p:
                    hit = bool(set(cols) & expected_columns(asked, p))
                    ok, bad = ok or hit, bad or not hit
            out["col_ok"], out["col_bad"] = int(ok), int(bad and not ok)
    if v:
        # does the row label name the asked measure, and nothing else? precision punishes "total liabilities AND EQUITY"
        qw = words(question) - _NOT_MEASURE
        fits = [(len(qw & (w - _NOT_MEASURE)) / len(w - _NOT_MEASURE), len(qw & w) / len(qw)) for c in cited for w in row_label(c["text"], v["raw"]) if w - _NOT_MEASURE and qw]
        if fits:
            out["row_known"] = 1
            out["row_prec"], out["row_rec"] = max(fits, key=lambda x: x[0] * x[1] + 0.01 * x[0])
    if prev is not None:
        out["prev_insufficient"] = int(bool(prev["insufficient"]))
        pc = (prev.get("features") or {}).get("claims") or []
        if pc:
            pv = first_value(pc[0]["claim"], question)
            if v and pv:
                same = v["raw"].rstrip("0.") == pv["raw"].rstrip("0.") or abs(v["value"] - pv["value"]) <= 0.006 * v["value"]
            else:
                a, b = words(claims[0]["claim"]), words(pc[0]["claim"])
                same = bool(a and b) and len(a & b) / min(len(a), len(b)) >= 0.7
            out["agree_prev"], out["disagree_prev"] = int(same), int(not same)
    return out
