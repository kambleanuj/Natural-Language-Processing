"""Turn a pipeline or agent result into what the app shows (nothing here invents content: every field comes from the run).

  citations   the passages the answer's [n] point to (n = position in the writer's prompt)
  claims      each sentence of the final draft with TriGate's per-claim clues: rule check (numbers, entities, periods
              found in the cited passage), NLI entailment / contradiction, LLM yes/no logit, and the claim model's P(supported)
  ledger      section E categories, kept separate:
                supported    claims shown in the answer: P(supported) >= 0.5 (basis "claim"), or the core claim of an answer TriGate
                             accepted although the claim model is unsure (basis "answer", shown as "accepted, unsure")
                inferred     values computed from evidence (decomposition or the agent's calculator)
                conflicting  evidence pairs the contradiction checker labels as a real contradiction
                explained    pairs that differ only in period / entity / scope / terminology (not contradictions)
                missing      claims dropped by the checker, an "insufficient evidence" draft, or a declined question
  stages      TriGate's decision for each draft; trace = the agent's think / do / see steps
"""
from __future__ import annotations

import itertools
import re

from ttwo.agent.tools import Tools
from ttwo.evidence.claims import REVENUE_FAMILY, build_fact
from ttwo.evidence.contradiction import compare as compare_facts

PASSAGE_KEYS = ("chunk_id", "title", "publisher", "published", "doc_type", "reported_period", "page", "source_family", "url")
EXPLAINED = {"different_period", "different_entity", "different_scope", "terminology"}


def passage_view(n: int, p: dict, full: dict | None = None) -> dict:
    src = full or p
    return {"n": n, **{k: src.get(k, p.get(k)) for k in PASSAGE_KEYS}, "text": p.get("text") or src.get("text", "")}


def _claim_rows(stage: dict, gate) -> list[dict]:
    f = stage.get("features")
    if not f or not f.get("claims"):
        return []
    probs = gate.claim.predict(f["claims"]) if gate is not None else [None] * len(f["claims"])
    rows = []
    for i, (c, p) in enumerate(zip(f["claims"], probs)):
        rows.append({"i": i, "claim": c["claim"], "cites": c["cites"], "p": None if p is None else round(float(p), 3),
                     "rule_ok": bool(c["rule_ok"]), "missing_numbers": c["n_missing_num"], "missing_entities": c["n_missing_ent"],
                     "missing_periods": c["n_missing_per"], "nli_entail": round(c["entail"], 3), "nli_contra": round(c["contra"], 3),
                     "self_check_logit": round(c["self_yes"], 2), "verifier_label": c.get("old_label")})
    return rows


def contradiction_scan(searcher, passages: list[dict], focus: str, nli=None, limit: int = 6) -> list[dict]:
    """Compare the best numeric sentence of every pair of evidence passages on the asked topic (rule checker, section E).
    Only pairs whose two facts give a value for the same metric (or two revenue-like metrics) are kept: other pairs
    are about different things and would only add noise. The checker's own accuracy is low (see the Lab card)."""
    out = []
    sents = []
    for p in passages[:limit]:
        best = Tools._best(Tools._sentences(p.get("text", "")), focus)
        if best is None:
            sents.append(None)
            continue
        c = searcher.by_id.get(p["chunk_id"], p)
        meta = {"published": p.get("published", ""), "publisher": p.get("publisher", ""), "source_family": c.get("source_family", "")}
        sents.append((best, build_fact(best, p.get("text", ""), meta, searcher.matcher)))
    for (i, a), (j, b) in itertools.combinations(enumerate(sents), 2):
        if a is None or b is None or not a[1].metric or not b[1].metric:
            continue
        same = a[1].metric == b[1].metric or {a[1].metric, b[1].metric} <= REVENUE_FAMILY
        has_val = lambda f: bool(f.values or f.change)
        if not same or not (has_val(a[1]) and has_val(b[1])):    # only pairs that report a value for the same (or a related) metric
            continue
        r = compare_facts(a[1], b[1], nli)
        if r["label"] not in EXPLAINED | {"contradiction", "consistent"}:
            continue
        out.append({"a_n": i + 1, "b_n": j + 1, "a": a[0], "b": b[0], "label": r["label"], "reasons": r["reasons"],
                    "a_fact": r["a"], "b_fact": r["b"], "a_src": _src(passages[i]), "b_src": _src(passages[j])})
    return out


def _src(p: dict) -> str:
    return f"{p.get('publisher')} · {str(p.get('published', ''))[:10]} · {p.get('doc_type') or ''}"


def case_view(r: dict, kind: str, searcher, gate, nli=None) -> dict:
    """kind: 'pipeline' or 'agent'."""
    stages = r.get("stages") or []
    last, d = stages[-1] if stages else (None, None)
    accepted = bool(d and d.get("action") == "accept")
    shown_stage = last if accepted else (max(stages, key=lambda x: x[1]["score"])[0] if stages else None)
    ps = (shown_stage or {}).get("_passages") or []
    citations = [passage_view(i, p, searcher.by_id.get(p["chunk_id"])) for i, p in enumerate(ps, 1)]
    claims = _claim_rows(shown_stage, gate) if shown_stage else []
    for c in claims:
        c["shown"] = accepted and (c["i"] == 0 or (c["p"] is not None and c["p"] >= 0.5))
    computed = list(dict.fromkeys(r.get("computed") or (shown_stage or {}).get("_computed") or []))
    scan = contradiction_scan(searcher, ps, r["query"], nli) if ps else []
    agent_pairs = [x for x in r.get("ledger", []) if x.get("source") == "compare"]

    missing = []
    if not accepted:
        if r.get("status") == "declined_by_agent":
            missing.append({"t": "The agent declined: " + (r.get("answer") or "").replace("I cannot answer this from the documents. ", ""),
                            "note": "decided by the planner before writing an answer"})
        elif shown_stage and shown_stage.get("insufficient"):
            missing.append({"t": "The writer found the retrieved evidence insufficient.", "note": "draft said INSUFFICIENT EVIDENCE"})
        else:
            missing.append({"t": "No draft reached TriGate's threshold.",
                            "note": f"best P(correct) = {max((x[1]['score'] for x in stages), default=0):.2f}; threshold {gate.hi1 if gate else 0.5:.2f}"})
    for c in claims:
        if accepted and not c["shown"]:
            missing.append({"t": c["claim"], "note": f"dropped by the checker: P(supported) = {c['p']:.2f}"})

    ledger = {
        # basis "claim": the claim model itself gives P(supported) >= 0.5. basis "answer": kept only because it is the
        # core claim of an answer TriGate accepted as a whole; the claim model alone is unsure (2026-12-14: the laptop
        # demo showed "SUPPORTED" next to P(supported) = 0.06, which reads like a bug).
        "supported": [{"t": c["claim"], "cites": c["cites"], "p": c["p"],
                       "basis": "claim" if (c["p"] is not None and c["p"] >= 0.5) else "answer"} for c in claims if c["shown"]],
        "inferred": [{"t": x} for x in computed],
        "conflicting": [x for x in scan if x["label"] == "contradiction"] +
                       [{"a": x["a"], "b": x["b"], "label": "contradiction", "reasons": x["reasons"], "agent": True}
                        for x in agent_pairs if x["status"] == "conflicting"],
        "explained": [x for x in scan if x["label"] in EXPLAINED],
        "consistent": [x for x in scan if x["label"] == "consistent"],
        "missing": missing,
    }
    stage_rows = [{"stage": s["stage"], "action": dd["action"], "score": round(dd["score"], 3),
                   "threshold": (gate.hi1 if s["stage"] == 1 else gate.hi2) if gate else None,
                   "answer": s["answer"], "insufficient": s.get("insufficient"),
                   "position": {k: v for k, v in (s.get("position") or {}).items() if isinstance(v, (int, float))},
                   "passages": len(s.get("_passages") or [])} for s, dd in stages]
    answer = r["answer"] if accepted else None
    return {
        "query": r["query"], "kind": kind, "status": r["status"], "accepted": accepted, "answer": answer,
        "best_unverified": None if accepted else (shown_stage or {}).get("answer"),
        "score": round(r.get("score") or 0.0, 3), "dropped": r.get("dropped", []), "citations": citations, "claims": claims,
        "ledger": ledger, "stages": stage_rows, "trace": r.get("trace", []), "seconds": r.get("seconds"),
        "evidence_pool": r.get("evidence", []), "n_tool_steps": r.get("n_tool_steps"), "n_answers": r.get("n_answers"),
        "periods": sorted({p.get("reported_period") for p in ps if p.get("reported_period")}),
    }


_CITE = re.compile(r"\[(\d+)\]")


def cited_numbers(text: str) -> list[int]:
    return [int(x) for x in _CITE.findall(text or "")]
