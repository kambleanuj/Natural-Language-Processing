"""Offline tests of the investigator agent: a scripted planner and fake components (no Ollama, no indexes)."""
from __future__ import annotations

import pytest

import ttwo.agent.agent as A
from ttwo.agent.tools import Tools, Workspace
from ttwo.ingest import entities as E

from test_contradiction_offline import ROWS  # noqa: E402

CHUNKS = {
    "c1": {"chunk_id": "c1", "title": "t", "publisher": "SEC EDGAR", "published": "2026-11-09", "doc_type": "8-K/EX-99.1", "reported_period": "Q2 FY2027",
           "page": None, "source_family": "sec", "text": "Net Bookings grew to $1.60 billion in the fiscal second quarter 2027. Other text here."},
    "c2": {"chunk_id": "c2", "title": "t", "publisher": "News", "published": "2026-11-10", "doc_type": "news_article", "reported_period": None,
           "page": None, "source_family": "news", "text": "Take-Two reported revenue of $1.60 billion for the fiscal second quarter 2027, analysts said."},
}


class FakeSearcher:
    def __init__(self):
        self.by_id, self.matcher, self.calls = CHUNKS, E.GazetteerMatcher(ROWS), []

    def search(self, q, strategy="auto", k=5):
        self.calls.append((q, strategy))
        ids = ["c1", "c2"] if "bookings" in q.lower() else []
        return {"results": [dict(CHUNKS[i]) for i in ids][:k], "reasons": []}


class ScriptLLM:
    def __init__(self, actions):
        self.actions, self.prompts = list(actions), []

    def generate_json(self, prompt, schema, system=None, max_tokens=300):
        self.prompts.append(prompt)
        return {"data": self.actions.pop(0), "seconds": 0.0}

    def generate(self, prompt, system=None, max_tokens=400):
        return {"text": "Net Bookings were $1.60 billion [1].", "seconds": 0.0}


class ScriptGate:
    def __init__(self, scores):
        self.scores = scores

    def decide(self, st):
        s = self.scores[st["stage"] - 1]
        if s >= 0.5:
            return {"action": "accept", "score": s, "text": st["answer"], "dropped": []}
        return {"action": "retry" if st["stage"] == 1 else "abstain", "score": s}


@pytest.fixture(autouse=True)
def no_models(monkeypatch):
    claims = [{"claim": "Net Bookings were $1.60 billion", "rule_ok": 0, "self_yes": -2.0}]
    monkeypatch.setattr(A, "answer_signals", lambda *a, **k: {"claims": claims, "period_ok": 1, "period_clash": 0})
    monkeypatch.setattr(A, "position_signals", lambda *a, **k: {"col_bad": 1})


def agent(actions, scores):
    llm = ScriptLLM(actions)
    return A.InvestigatorAgent(llm, FakeSearcher(), investigator=None, verifier=None, gate=ScriptGate(scores)), llm


def test_search_then_accept():
    ag, _ = agent([{"thought": "find it", "action": "search", "query": "net bookings Q2 FY2027", "strategy": "bm25"},
                   {"thought": "have it", "action": "answer", "passages": [1]}], [0.9])
    r = ag.run("What were net bookings in Q2 FY2027?")
    assert r["status"] == "answered" and r["n_tool_steps"] == 1 and r["answer_evidence_ids"][0] == 1
    assert [t["action"] for t in r["trace"]] == ["search", "answer"]
    assert ag.s.calls[0] == ("net bookings Q2 FY2027", "bm25")


def test_rejected_answer_feeds_reasons_back_then_second_answer():
    ag, llm = agent([{"thought": "a", "action": "search", "query": "net bookings"},
                     {"thought": "b", "action": "answer", "passages": [2]},
                     {"thought": "c", "action": "read", "passages": [1]},
                     {"thought": "d", "action": "answer", "passages": [1]}], [0.2, 0.8])
    r = ag.run("q")
    assert r["status"] == "answered_after_retry" and r["n_answers"] == 2
    # the planner saw the checker's reasons before its next step
    assert "different period" in llm.prompts[2] and "not supported" in llm.prompts[2]
    assert r["answer_evidence_ids"][:2] == [1, 2]


def test_second_rejection_abstains():
    ag, _ = agent([{"thought": "a", "action": "search", "query": "net bookings"}, {"thought": "b", "action": "answer"},
                   {"thought": "c", "action": "read", "passages": [1]}, {"thought": "d", "action": "answer"}], [0.2, 0.1])
    assert ag.run("q")["status"] == "abstained"


def test_decline_without_answer():
    ag, _ = agent([{"thought": "FY2031 is in the future", "action": "decline", "query": "FY2031 not reported yet"}], [])
    r = ag.run("Net bookings in FY2031?")
    assert r["status"] == "declined_by_agent" and "FY2031" in r["answer"] and r["n_tool_steps"] == 0


def test_budget_forces_an_answer_and_repeats_are_blocked():
    same = {"thought": "again", "action": "search", "query": "net bookings"}
    ag, _ = agent([dict(same) for _ in range(A.MAX_TOOL_STEPS)], [0.9])
    r = ag.run("q")
    assert r["n_tool_steps"] == A.MAX_TOOL_STEPS and r["status"] == "answered"
    assert sum("already did exactly this" in t["observation"] for t in r["trace"]) == A.MAX_TOOL_STEPS - 1


def test_answer_without_evidence_is_refused_then_declines():
    ag, _ = agent([{"thought": "x", "action": "answer"}] * A.MAX_TOOL_STEPS + [{"thought": "y", "action": "decline"}], [])
    r = ag.run("q")
    # every answer is refused (no evidence); when the budget is used up the agent stops without an answer
    assert r["status"] == "abstained" and r["trace"][0]["observation"].startswith("There is no evidence") and r["n_answers"] == 0


def test_calculate_is_safe_and_correct():
    ws, t = Workspace(), Tools(FakeSearcher(), None)
    assert "refused" in t.calculate(ws, "1600 - 1960")                 # nothing found yet: numbers would be invented
    ws.add({"chunk_id": "x", "text": "Net Bookings were $1.60 billion, down from $1,960 million.", "publisher": "p", "published": "2026"})
    assert "-18.3673" in t.calculate(ws, "(1,600 - 1,960) / 1960 * 100", "change %")
    assert "refused: 480" in t.calculate(ws, "480 - 1960")
    assert "cannot compute" in t.calculate(ws, "__import__('os').system('echo hi')")
    assert ws.computed == ["change %: (1,600 - 1,960) / 1960 * 100 = -18.3673"]


def test_second_answer_needs_new_work_first():
    ag, llm = agent([{"thought": "a", "action": "search", "query": "net bookings"}, {"thought": "b", "action": "answer"},
                     {"thought": "c", "action": "answer"}, {"thought": "d", "action": "decline"}], [0.2])
    r = ag.run("q")
    assert r["trace"][2]["observation"].startswith("There is no new evidence") and r["n_answers"] == 1 and r["status"] == "abstained"


def test_compare_uses_contradiction_checker():
    ws, t = Workspace(), Tools(FakeSearcher(), None)
    t.search(ws, "net bookings")
    out = t.compare(ws, 1, 2, "net bookings fiscal second quarter 2027")
    assert out.startswith("compare E1 vs E2") and ws.ledger[-1]["source"] == "compare"
    assert "TERMINOLOGY" in out          # Net Bookings vs "revenue": different metrics, not a contradiction


def test_budget_after_rejected_answer_terminates():
    # regression: forced answer at budget end was refused forever ("no new work") -> GraphRecursionError
    acts = [{"thought": "a", "action": "search", "query": "net bookings"}, {"thought": "b", "action": "answer"}]
    acts += [{"thought": "c", "action": "read", "passages": [1]}] * (A.MAX_TOOL_STEPS - 1) + [{"thought": "d", "action": "answer"}]
    ag, _ = agent(acts, [0.2, 0.3])
    r = ag.run("q")
    assert r["status"] == "abstained"

    acts = [{"thought": "a", "action": "search", "query": "net bookings"}] + [{"thought": "x", "action": "read", "passages": [1]}] * (A.MAX_TOOL_STEPS - 2)
    acts += [{"thought": "b", "action": "answer"}, {"thought": "c", "action": "answer"}]   # rejected, then refused (no new work) at budget end
    ag, _ = agent(acts, [0.2])
    assert ag.run("q")["status"] == "abstained"


# ---------------------------------------------------------------- warm start (pipeline's first stage, then the agent)
class FakeRunner:
    """Stands in for ttwo.gate.run.StageRunner.stage1: the pipeline's first search + draft (one passage, c2)."""
    def __init__(self):
        self.calls = 0

    def stage1(self, q):
        self.calls += 1
        return {"stage": 1, "answer": "Revenue was $1.60 billion [1].", "insufficient": False, "features": {"claims": [], "period_ok": 1, "period_clash": 0},
                "position": {"col_bad": 0}, "passages": ["c2"], "_passages": [dict(CHUNKS["c2"])], "_computed": ["x: 1 + 1 = 2"]}


def warm_agent(actions, scores):
    llm = ScriptLLM(actions)
    return A.InvestigatorAgent(llm, FakeSearcher(), investigator=None, verifier=None, gate=ScriptGate(scores), runner=FakeRunner()), llm


def test_warm_start_accepted_is_the_pipeline_answer():
    ag, llm = warm_agent([], [0.9])
    r = ag.run("q")
    assert r["status"] == "answered" and r["answer"].startswith("Revenue") and llm.prompts == []      # planner never called
    assert [t["action"] for t in r["trace"]] == ["warm_start"] and r["answer_evidence_ids"] == [1] and r["n_tool_steps"] == 0
    assert r["computed"] == ["x: 1 + 1 = 2"]


def test_warm_start_rejected_hands_over_to_planner():
    ag, llm = warm_agent([{"thought": "wrong metric; search net bookings", "action": "search", "query": "net bookings", "strategy": "bm25"},
                          {"thought": "E2 has it", "action": "answer", "passages": [2]}], [0.2, 0.8])
    r = ag.run("q")
    assert r["status"] == "answered_after_retry" and r["n_answers"] == 2 and r["n_tool_steps"] == 1
    assert "pipeline first search" in llm.prompts[0] and "RETRY" in llm.prompts[0] and "E1 (News" in llm.prompts[0]
    assert r["answer_evidence_ids"][0] == 2               # c1 was found by the agent's own search, after E1 = c2


def test_warm_start_needs_new_work_and_second_rejection_abstains():
    ag, _ = warm_agent([{"thought": "same", "action": "answer"}, {"thought": "read", "action": "read", "passages": [1]},
                        {"thought": "again", "action": "answer"}], [0.2, 0.1])
    r = ag.run("q")
    assert r["trace"][1]["observation"].startswith("There is no new evidence") and r["status"] == "abstained" and r["n_answers"] == 2


def test_warm_start_low_score_abstains_like_pipeline():
    class LowGate(ScriptGate):
        def decide(self, st):
            return {"action": "abstain", "score": 0.01}
    ag = A.InvestigatorAgent(ScriptLLM([]), FakeSearcher(), None, None, LowGate([]), runner=FakeRunner())
    r = ag.run("q")
    assert r["status"] == "abstained" and len(r["trace"]) == 1


class FakePicker:
    """Stands in for PoolRank: always picks c1 (the passage with the right metric)."""
    def select(self, searcher, query, stage1_ids, k=8):
        import numpy as np
        return ["c1"], np.array([0.9])


def test_poolrank_seeds_workspace_on_retry_and_allows_direct_answer():
    runner = FakeRunner()
    runner.picker = FakePicker()
    llm = ScriptLLM([{"thought": "E2 from the pooled search has it", "action": "answer", "passages": []}])
    ag = A.InvestigatorAgent(llm, FakeSearcher(), investigator=None, verifier=None, gate=ScriptGate([0.2, 0.8]), runner=runner)
    r = ag.run("q")
    assert "pooled search (PoolRank" in llm.prompts[0] and "E2 (SEC EDGAR" in llm.prompts[0]
    assert r["status"] == "answered_after_retry" and r["n_tool_steps"] == 0      # answering right away is allowed: new evidence
    assert r["answer_evidence_ids"][:2] == [2, 1]                                # PoolRank's pick comes before the rest


def test_poolrank_not_used_when_first_answer_accepted():
    runner = FakeRunner()
    runner.picker = FakePicker()
    ag = A.InvestigatorAgent(ScriptLLM([]), FakeSearcher(), None, None, ScriptGate([0.9]), runner=runner)
    r = ag.run("q")
    assert r["status"] == "answered" and len(r["evidence"]) == 1
