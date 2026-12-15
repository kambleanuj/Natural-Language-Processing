"""TriGate's control loop as a LangGraph state graph (sections D and F: retrieve -> draft -> verify -> search again or abstain).

What LangGraph does underneath (so it can be explained in the exam):
- A StateGraph is a small state machine. The *state* is one Python dict (TypedDict below) that every node can read.
- A *node* is an ordinary Python function: it receives the current state and returns only the keys it changes;
  LangGraph writes those keys into the state (default: overwrite) before the next node runs.
- An *edge* says which node runs next. A *conditional edge* calls a routing function on the state and picks the
  next node from its return value. That is where the accept / search again / abstain decision becomes control flow.
- compile() checks the graph (every node reachable, END reachable) and returns a runnable; invoke() runs it from START
  until END and returns the final state.

The graph:
    START -> search_and_draft_1 -> check --accept/abstain--> finish -> END
                                     |
                                     +--retry--> search_and_draft_2 -> check
Nodes reuse our own components (StageRunner: hybrid retrieval + LLM draft + clues; TriGate: calibrated scorer), so the
decisions are identical to ttwo.gate.trigate.answer_text (tested in tests/test_trigate_graph.py). LangGraph only runs the loop.
No LangSmith tracing is used: nothing leaves the machine unless LANGSMITH_TRACING is set, and we never set it.
"""
from __future__ import annotations

from typing import TypedDict

from langgraph.graph import END, START, StateGraph

from ttwo.gate.trigate import TriGate, finish

MAX_SEARCHES = 2          # first search + one targeted retry (decided 2026-12-13, see docs/TriGate_results.md)


class GateState(TypedDict, total=False):
    query: str
    stages: list          # [(stage dict, decision dict or None until checked), ...], one entry per search
    result: dict


def build_graph(gate: TriGate, runner):
    """Return the compiled graph. `runner` needs stage1(query) and stage2(query, s1) (ttwo.gate.run.StageRunner)."""

    def search_and_draft_1(state: GateState) -> dict:
        s1 = runner.stage1(state["query"])
        return {"stages": [(s1, None)]}

    def search_and_draft_2(state: GateState) -> dict:
        s1 = state["stages"][0][0]
        s2 = runner.stage2(state["query"], s1)
        return {"stages": state["stages"] + [(s2, None)]}

    def check(state: GateState) -> dict:
        # score the newest draft with the calibrated TriGate scorer and store its decision
        st, _ = state["stages"][-1]
        d = gate.decide(st)
        if d["action"] == "retry" and len(state["stages"]) >= MAX_SEARCHES:
            d = {**d, "action": "abstain"}
        return {"stages": state["stages"][:-1] + [(st, d)]}

    def route(state: GateState) -> str:
        return "search_and_draft_2" if state["stages"][-1][1]["action"] == "retry" else "finish"

    def finish_node(state: GateState) -> dict:
        return {"result": finish(state["query"], state["stages"])}

    g = StateGraph(GateState)
    g.add_node("search_and_draft_1", search_and_draft_1)
    g.add_node("search_and_draft_2", search_and_draft_2)
    g.add_node("check", check)
    g.add_node("finish", finish_node)
    g.add_edge(START, "search_and_draft_1")
    g.add_edge("search_and_draft_1", "check")
    g.add_edge("search_and_draft_2", "check")
    g.add_conditional_edges("check", route, {"search_and_draft_2": "search_and_draft_2", "finish": "finish"})
    g.add_edge("finish", END)
    return g.compile()


def run_graph(graph, query: str, on_stage=None) -> dict:
    """on_stage(stage dict, decision dict) is called each time TriGate has decided on a draft (the app shows it live)."""
    if on_stage is None:
        return graph.invoke({"query": query, "stages": []})["result"]
    told = 0
    for st in graph.stream({"query": query, "stages": []}, stream_mode="values"):
        decided = [x for x in st.get("stages", []) if x[1] is not None]
        for s, d in decided[told:]:
            on_stage(s, d)
        told = len(decided)
    return st["result"]
