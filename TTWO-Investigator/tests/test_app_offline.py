"""Offline tests of the app's own logic (no Ollama, no indexes, no browser).

Covered: live step callbacks (agent and pipeline graph), the case view (ledger kept in separate sections, numbers only
from the run), the contradiction scan filter, the relationship index's incremental add, period detection for uploads,
and the Lab's behaviour when a result file is missing (it must say so, never show a number).
"""
from __future__ import annotations

import json

import numpy as np

import ttwo.agent.agent as A
from ttwo.app import lab, view
from ttwo.app.live import guess_period
from ttwo.gate.graph import build_graph, run_graph
from ttwo.retrieval.structured import StructuredIndex

from test_agent_offline import CHUNKS, FakeSearcher, ScriptGate, ScriptLLM, no_models  # noqa: F401  (fixture used by name)
from test_trigate_graph import FakeRunner as GraphRunner, ScriptedGate, _stage


class ClaimLR:
    def predict(self, rows):
        return np.array([0.9, 0.2][:len(rows)])


class Gate:
    claim, hi1, hi2 = ClaimLR(), 0.5, 0.5


def _claims():
    c = {"cites": [1], "rule_ok": 1, "n_missing_num": 0, "n_missing_ent": 0, "n_missing_per": 0, "entail": 0.9, "contra": 0.01, "self_yes": 2.0, "old_label": "supported"}
    return [{**c, "claim": "Net Bookings were $1.60 billion [1]."}, {**c, "claim": "This is 18% lower [1].", "rule_ok": 0}]


def _result(action, score=0.8):
    st = {"stage": 1, "answer": "Net Bookings were $1.60 billion [1].", "insufficient": False, "features": {"claims": _claims()},
          "position": {"col_bad": 0, "cite_period": 1}, "_passages": [dict(CHUNKS["c1"]), dict(CHUNKS["c2"])], "_computed": ["change: 1600 - 1960 = -360"]}
    d = {"action": action, "score": score}
    return {"query": "What were net bookings in Q2 FY2027?", "status": "answered" if action == "accept" else "abstained",
            "answer": "Net Bookings were $1.60 billion [1]." if action == "accept" else "I cannot answer this reliably from the documents.",
            "score": score, "dropped": [], "stages": [(st, d)]}


def test_case_view_keeps_ledger_sections_apart():
    v = view.case_view(_result("accept"), "pipeline", FakeSearcher(), Gate())
    L = v["ledger"]
    assert v["accepted"] and [c["t"] for c in L["supported"]] == ["Net Bookings were $1.60 billion [1]."]
    assert L["inferred"] == [{"t": "change: 1600 - 1960 = -360"}]
    assert [m["note"].startswith("dropped by the checker") for m in L["missing"]] == [True]       # the 0.2 claim
    assert [c["n"] for c in v["citations"]] == [1, 2] and v["citations"][0]["publisher"] == "SEC EDGAR"
    # Net Bookings vs "revenue" of the same amount: the checker calls it terminology, never a contradiction
    assert [x["label"] for x in L["explained"]] == ["terminology"] and L["conflicting"] == []
    json.dumps(v)                                                     # everything the page receives is plain JSON


def test_case_view_abstained_shows_no_answer_but_the_unverified_draft():
    v = view.case_view(_result("abstain", 0.1), "pipeline", FakeSearcher(), Gate())
    assert v["answer"] is None and v["best_unverified"].startswith("Net Bookings") and v["ledger"]["supported"] == []
    assert v["ledger"]["missing"][0]["t"].startswith("No draft reached")


def test_contradiction_scan_skips_pairs_about_different_metrics():
    s = FakeSearcher()
    a = {"chunk_id": "x1", "publisher": "p", "published": "2026-11-09", "text": "Net Bookings were $1.60 billion in the quarter."}
    b = {"chunk_id": "x2", "publisher": "p", "published": "2026-11-09", "text": "The company has 12,000 employees in 2026."}
    assert view.contradiction_scan(s, [a, b], "net bookings") == []


def test_agent_on_step_streams_every_step():
    llm = ScriptLLM([{"thought": "find", "action": "search", "query": "net bookings"}, {"thought": "have it", "action": "answer", "passages": [1]}])
    ag = A.InvestigatorAgent(llm, FakeSearcher(), investigator=None, verifier=None, gate=ScriptGate([0.9]))
    seen = []
    r = ag.run("q", on_step=seen.append)
    assert [t["action"] for t in seen] == ["search", "answer"] == [t["action"] for t in r["trace"]] and r["status"] == "answered"


def test_pipeline_on_stage_reports_each_decision():
    g = build_graph(ScriptedGate({1: ("retry", 0.3), 2: ("accept", 0.8)}), GraphRunner([_stage(1), _stage(2)]))
    seen = []
    r = run_graph(g, "q", on_stage=lambda s, d: seen.append((s["stage"], d["action"])))
    assert seen == [(1, "retry"), (2, "accept")] and r["status"] == "answered_after_retry"


def test_structured_add_doc_equals_build(tmp_path):
    chunks = [{"chunk_id": "d1:0000", "doc_id": "d1", "char_start": 0, "char_end": 50}, {"chunk_id": "d2:0000", "doc_id": "d2", "char_start": 0, "char_end": 50}]
    ents = [{"doc_id": "d1", "entities": [{"entity_id": "org:take_two", "start": 3, "end": 10}]},
            {"doc_id": "d2", "entities": [{"entity_id": "org:take_two", "start": 5, "end": 12}, {"entity_id": "game:gta", "start": 20, "end": 25}]}]
    rels = [{"doc_id": "d2", "relation": "metric_value", "subject": "org:take_two", "metric": "metric:net_bookings", "value": 1.6e9,
             "kind": "level", "period": "Q2 FY2027", "sentence": [0, 40]}]
    (tmp_path / "e").write_text("".join(json.dumps(e) + "\n" for e in ents)); (tmp_path / "r").write_text("".join(json.dumps(r) + "\n" for r in rels))
    full = StructuredIndex.build(chunks, tmp_path / "e", tmp_path / "r")
    (tmp_path / "e1").write_text(json.dumps(ents[0]) + "\n"); (tmp_path / "r1").write_text("")
    inc = StructuredIndex.build(chunks[:1], tmp_path / "e1", tmp_path / "r1")
    inc.add_doc(chunks[1:], ents[1]["entities"], rels)
    assert dict(inc.chunk_ents) == dict(full.chunk_ents) and dict(inc.df) == dict(full.df) and inc.n == full.n
    assert dict(inc.chunk_facts) == dict(full.chunk_facts)


def test_guess_period_from_upload_text():
    assert guess_period("Results for the quarter ended September 30, 2026. Net Bookings ...")[0] == "Q2 FY2027"
    assert guess_period("No period here.") == (None, None)


def test_lab_says_missing_instead_of_inventing(monkeypatch, tmp_path):
    monkeypatch.setattr(lab, "RES", tmp_path)
    cards = lab.all_cards()
    assert cards and all(c["label"] == "missing" and c["rows"] == [] for c in cards if c["id"] in ("retrieval", "classify", "verifier"))
    assert all(not c["rows"] for c in cards)


class LowClaimGate(Gate):
    class claim:                                                  # noqa: N801
        @staticmethod
        def predict(rows):
            return np.array([0.06, 0.2][:len(rows)])


def test_core_claim_with_low_claim_score_is_marked_accepted_unsure():
    """2026-12-14: an accepted answer's core claim with claim-model P 0.06 was shown as plainly SUPPORTED."""
    v = view.case_view(_result("accept"), "pipeline", FakeSearcher(), LowClaimGate())
    assert [(c["basis"], c["p"]) for c in v["ledger"]["supported"]] == [("answer", 0.06)]
    v2 = view.case_view(_result("accept"), "pipeline", FakeSearcher(), Gate())
    assert [c["basis"] for c in v2["ledger"]["supported"]] == ["claim"]
