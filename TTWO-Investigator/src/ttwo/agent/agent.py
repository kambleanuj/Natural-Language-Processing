"""Investigator agent (sections D + E + F): the LLM decides its own investigation steps; TriGate decides when to stop.

How it works (a ReAct-style loop, built as a LangGraph state graph):
  plan   the LLM reads the question, the steps taken so far and their observations, and writes a short THOUGHT and the
         next ACTION as JSON (constrained decoding: Ollama only allows tokens that keep the JSON valid against ACTION_SCHEMA).
  act    the chosen tool runs (search / investigate / read / calculate / compare; ttwo.agent.tools); its observation is
         appended to the trace, and the loop goes back to plan.
  write  when the planner chooses "answer", a separate grounded writer (ttwo.generation.answer, cite-every-sentence prompt)
         writes the answer from the evidence passages the planner selected, plus any computed values.
  check  TriGate scores the answer (calibrated P(correct), section F). Accept if P >= threshold. Otherwise the checker's
         reasons ("number taken from the wrong table column", "claim X not supported") go back to the planner as an
         observation, and the planner may investigate further and answer once more. The second answer is accepted or declined.
  decline the planner may also decline (e.g. a future period that cannot be reported yet).
Budgets: at most MAX_TOOL_STEPS tool calls and MAX_ANSWERS answers, so every question ends.

Warm start (optional, warm_start=True; added 2026-12-13): before the first plan, the fixed pipeline's first stage runs
(router search or decomposition, grounded draft, TriGate check). Its passages become E1..En of the workspace and its draft
counts as answer 1. TriGate then decides as in the pipeline:
  accept  -> finish (identical to the pipeline's answer; easy questions cost one search)
  abstain -> finish (score below TriGate's low threshold: the pipeline also stops here)
  retry   -> the planner takes over with TriGate's reasons as its first observation. The agent replaces the pipeline's
             fixed "targeted second search": it investigates with its tools and may answer once more (stage 2 of TriGate).
This rule was fixed before the warm-start dev run and was not tuned afterwards.

PoolRank (optional, when the runner has a picker; added 2026-12-13, docs/PoolRank_results.md): on a retry, the learned
picker's 8 passages (chosen from the pooled results of all retrievers) are added to the workspace before the planner
starts, and they fill the writer's prompt after the passages the planner chose. The planner still decides what to do.

What is "agentic" here, and what is not: the LLM chooses which tools to use, in which order, with which queries, and when it
has enough evidence; the trained components (retrievers, NLI, contradiction checker, TriGate) are its skills. The facts always
come from the documents: the planner never answers from memory, and the final answer may only cite found passages.
"""
from __future__ import annotations

import json
import time
from typing import TypedDict

from langgraph.graph import END, START, StateGraph

from ttwo.agent.tools import SNIPPET, STRATEGIES, Tools, Workspace, header
from ttwo.gate.signals import answer_signals, is_insufficient, position_signals
from ttwo.gate.trigate import finish as gate_finish
from ttwo.generation.answer import generate_answer

MAX_TOOL_STEPS = 6
MAX_ANSWERS = 2
MAX_PASSAGES = 8          # the writer's prompt must fit the 4,096-token context
TOOLS = ("search", "investigate", "read", "calculate", "compare")

ACTION_SCHEMA = {
    "type": "object",
    "properties": {
        "thought": {"type": "string"},
        "action": {"type": "string", "enum": list(TOOLS) + ["answer", "decline"]},
        "query": {"type": "string"},
        "strategy": {"type": "string", "enum": list(STRATEGIES)},
        "passages": {"type": "array", "items": {"type": "integer"}},
        "expression": {"type": "string"},
        "label": {"type": "string"},
    },
    "required": ["thought", "action"],
}

PLANNER_SYSTEM = """You are an investigator of documents about Take-Two Interactive (SEC filings, investor-relations releases, news).
You never answer from memory: every fact must come from evidence passages (E1, E2, ...) that you find with the tools.
Each turn, write a short thought, then choose ONE action as JSON.

Actions:
- search: find passages. Fields: query (include company/game, metric and period words), strategy:
    auto (default, router mixes all retrievers), bm25 (exact financial terms like "net bookings fiscal second quarter 2027"),
    dense (meaning-based, paraphrased questions), lsa (topics), structured (relationships: owners, studios, executives), hybrid (all, equal weights).
- investigate: split a complex question (comparison, change over time, two facts combined, who owns/leads) into sub-questions and
    gather evidence for each. Field: query.
- read: show the full text of one passage. Field: passages=[n].
- calculate: arithmetic on numbers from the passages (difference, % change). Fields: expression (e.g. "(1600-1960)/1960*100"), label.
- compare: check whether two passages that report the same thing contradict each other or differ only in period, source,
    scope or terminology. Fields: passages=[a, b], query (what is compared, e.g. "net bookings Q2 FY2027").
- answer: you have the evidence. Field: passages = the E-numbers that contain it (most relevant first, at most 8).
- decline: the documents cannot contain the answer (e.g. a future period not reported yet, another company, a false premise).
    Field: query = what is missing.

Examples of valid actions:
{"thought": "I need the Q2 FY2027 figure; exact financial wording suits BM25.", "action": "search", "query": "net bookings fiscal second quarter 2027", "strategy": "bm25"}
{"thought": "E2 and E4 give both quarters; compute the change.", "action": "calculate", "expression": "(1600-1960)/1960*100", "label": "net bookings change Q2 FY2026 to Q2 FY2027 in %"}
{"thought": "E2 and E4 contain both figures.", "action": "answer", "passages": [2, 4]}
The search words go in "query" (not in "label"); "label" is only for calculate and should name the unit.

Rules: fiscal years end March 31 (Q2 FY2027 = July-September 2026). Net Bookings, GAAP net revenue and retail sales are
different metrics. Check the period of a number before using it. If a search finds nothing useful, change the words AND the
strategy (e.g. dense -> bm25 or auto) before declining. Use only numbers that are written in the passages. Do not repeat an action you already took. Answer as soon as the evidence is there."""


class AgentState(TypedDict, total=False):
    question: str
    ws: Workspace
    trace: list            # [{"step", "thought", "action", "args", "observation", "seconds"}]
    pending: dict          # the planner's chosen action
    attempts: list         # [(stage dict, TriGate decision)] for each answer
    pool_ids: list         # E-numbers of PoolRank's picks (empty without a picker)
    n_tools: int
    result: dict


class InvestigatorAgent:
    def __init__(self, llm, searcher, investigator, verifier, gate, nli=None, writer_llm=None, runner=None):
        self.llm, self.s, self.ver, self.gate = llm, searcher, verifier, gate
        self.writer = writer_llm or llm
        self.runner = runner          # ttwo.gate.run.StageRunner; given -> warm start from the pipeline's first stage
        self.tools = Tools(searcher, investigator, nli)
        self.graph = self._build()

    # ------------------------------------------------------------------ planner prompt
    def _prompt(self, st: AgentState) -> str:
        lines = [f"Question: {st['question']}", ""]
        trace = st["trace"]
        for i, t in enumerate(trace):
            obs = t["observation"] if i >= len(trace) - 3 else t["observation"].split("\n")[0] + " [details omitted]"
            args = ", ".join(f"{k}={v!r}" for k, v in t["args"].items())
            lines += [f"Step {t['step']}. Thought: {t['thought']}", f"Action: {t['action']}({args})", f"Observation: {obs}", ""]
        ws = st["ws"]
        if ws.pool:
            lines.append("Evidence found so far: " + "; ".join(header(i, p) for i, p in enumerate(ws.pool, 1)))
        if ws.computed:
            lines.append("Computed: " + " | ".join(ws.computed[-4:]))
        left = MAX_TOOL_STEPS - st["n_tools"]
        lines.append(f"Tool steps left: {left}. Answers left: {MAX_ANSWERS - len(st['attempts'])}.")
        lines.append("Next action as JSON:")
        return "\n".join(lines)

    # ------------------------------------------------------------------ nodes
    def warm_start(self, st: AgentState) -> dict:
        """Run the pipeline's first stage and put its passages, computed values and checked draft into the workspace."""
        t0 = time.perf_counter()
        s1 = self.runner.stage1(st["question"])
        ws = st["ws"]
        s1["evidence_ids"] = [ws.add(p)[0] for p in s1["_passages"]]
        ws.computed.extend(c for c in (s1.get("_computed") or []) if c not in ws.computed)
        d = self.gate.decide(s1)
        lines = [f"pipeline first search: {len(s1['_passages'])} passages"]
        for e, p in zip(s1["evidence_ids"], s1["_passages"]):
            text = " ".join(p["text"].split())
            lines.append(f"  {header(e, p)}: " + text[:SNIPPET] + ("..." if len(text) > SNIPPET else ""))
        pool_ids = []
        picker = getattr(self.runner, "picker", None)
        if picker is not None and d["action"] == "retry":
            from ttwo.retrieval.poolrank import as_passage
            ids, probs = picker.select(self.s, st["question"], s1["passages"])
            lines.append(f"pooled search (PoolRank, learned picker over all retrievers): {len(ids)} passages")
            for cid, pr in zip(ids, probs):
                p = as_passage(self.s, cid)
                e, _ = ws.add(p)
                pool_ids.append(e)
                text = " ".join(p["text"].split())
                lines.append(f"  {header(e, p)} [P(has answer) {pr:.2f}]: " + text[:SNIPPET] + ("..." if len(text) > SNIPPET else ""))
        step = {"step": 1, "thought": "Start from the pipeline's first search and draft.", "action": "warm_start", "args": {},
                "observation": "\n".join(lines) + "\n" + self._feedback(s1, d), "seconds": round(time.perf_counter() - t0, 2)}
        return {"attempts": [(s1, d)], "trace": [step], "pool_ids": pool_ids}

    def plan(self, st: AgentState) -> dict:
        ws = st["ws"]
        if st["n_tools"] >= MAX_TOOL_STEPS:
            a = {"thought": "Tool budget used up.", "action": "answer" if ws.pool else "decline", "passages": [], "query": "no evidence found"}
            return {"pending": {**a, "_seconds": 0.0, "_forced": True}}
        r = self.llm.generate_json(self._prompt(st), ACTION_SCHEMA, system=PLANNER_SYSTEM)
        a = r["data"] if isinstance(r["data"], dict) and r["data"].get("action") else None
        if a is None:          # constrained decoding should prevent this; fall back to a safe default
            a = {"thought": "(planner output unreadable)", "action": "search" if not ws.pool else "answer", "query": st["question"], "strategy": "auto"}
        return {"pending": {**a, "_seconds": r["seconds"]}}

    def act(self, st: AgentState) -> dict:
        a, ws, t0 = st["pending"], st["ws"], time.perf_counter()
        name = a["action"]
        args = {k: a[k] for k in ("query", "strategy", "passages", "expression", "label") if a.get(k) not in (None, "", [])}
        done = [(t["action"], t["args"]) for t in st["trace"]]
        if (name, args) in done:
            obs = "You already did exactly this. Choose a different action."
        elif name == "search":
            obs = self.tools.search(ws, a.get("query") or st["question"], a.get("strategy", "auto"))
        elif name == "investigate":
            obs = self.tools.investigate(ws, a.get("query") or st["question"])
        elif name == "read":
            obs = self.tools.read(ws, (a.get("passages") or [0])[0])
        elif name == "calculate":
            obs = self.tools.calculate(ws, a.get("expression", ""), a.get("label", ""))
        else:  # compare
            ps = a.get("passages") or []
            obs = self.tools.compare(ws, ps[0], ps[1], a.get("query") or st["question"]) if len(ps) >= 2 else "compare needs passages=[a, b]."
        step = {"step": len(st["trace"]) + 1, "thought": a.get("thought", ""), "action": name, "args": args, "observation": obs,
                "seconds": round(a.get("_seconds", 0) + time.perf_counter() - t0, 2)}
        return {"trace": st["trace"] + [step], "n_tools": st["n_tools"] + 1}

    def write_and_check(self, st: AgentState) -> dict:
        a, ws, q, t0 = st["pending"], st["ws"], st["question"], time.perf_counter()
        refuse = "There is no evidence yet. Search first." if not ws.pool else None
        fresh_pool = st["trace"] and st["trace"][-1]["action"] == "warm_start" and st.get("pool_ids")   # PoolRank added new passages
        if refuse is None and st["attempts"] and st["trace"] and st["trace"][-1]["action"] in ("answer", "warm_start") and not fresh_pool:
            # a rejected answer must be followed by new work, otherwise the same draft would just be written again
            refuse = "There is no new evidence since the rejected answer. Search, read or calculate first, or decline."
        if refuse:
            step = {"step": len(st["trace"]) + 1, "thought": a.get("thought", ""), "action": "answer", "args": {},
                    "observation": refuse, "seconds": a.get("_seconds", 0)}
            return {"trace": st["trace"] + [step], "n_tools": st["n_tools"] + 1}
        chosen = [e for e in dict.fromkeys(a.get("passages") or []) if ws.get(e)]
        rest = [e for e in st.get("pool_ids", []) if e not in chosen]                 # PoolRank's picks next (if any)
        ids = (chosen + rest + [e for e in range(1, len(ws.pool) + 1) if e not in chosen and e not in rest])[:MAX_PASSAGES]
        ps = [ws.get(e) for e in ids]
        g = generate_answer(self.writer, q, ps, ws.computed or None)
        t1 = time.perf_counter()
        ins = is_insufficient(g["text"])
        k = len(st["attempts"]) + 1
        prev = st["attempts"][-1][0] if st["attempts"] else None
        f = None if ins else answer_signals(self.s, self.ver, self.writer, q, g["text"], self.s.search(q, "auto", 6), ps)
        stage = {"stage": k, "answer": g["text"], "insufficient": ins, "features": f, "passages": [p["chunk_id"] for p in ps],
                 "evidence_ids": ids, "draft_seconds": round(t1 - t0, 2), "check_seconds": round(time.perf_counter() - t1, 2), "_passages": ps}
        stage["position"] = position_signals(q, stage, ps, prev)
        d = self.gate.decide(stage)
        if d["action"] == "retry" and (k >= MAX_ANSWERS or st["n_tools"] >= MAX_TOOL_STEPS):
            d = {**d, "action": "abstain"}
        step = {"step": len(st["trace"]) + 1, "thought": a.get("thought", ""), "action": "answer", "args": {"passages": ids},
                "observation": self._feedback(stage, d), "seconds": round(a.get("_seconds", 0) + time.perf_counter() - t0, 2)}
        return {"attempts": st["attempts"] + [(stage, d)], "trace": st["trace"] + [step]}

    def _feedback(self, stage: dict, d: dict) -> str:
        """What the checker tells the planner. Built from TriGate's clues, so the planner knows WHAT to fix."""
        head = f"draft answer: {stage['answer'][:300]}\nchecker (TriGate): P(correct) = {d['score']:.2f} -> {d['action'].upper()}"
        if d["action"] == "accept":
            return head
        f, p = stage["features"], stage["position"]
        if f is None:
            return head + "\n  the writer found the evidence insufficient; search for the missing part or decline."
        why = []
        if p.get("col_bad"):
            why.append("a number seems to come from a table column for a different period than asked")
        if f.get("period_clash") or not f.get("period_ok", 1):
            why.append("the asked period is not stated in the cited evidence")
        for c in f["claims"]:
            if not c["rule_ok"] or c["self_yes"] < 0:
                why.append(f"not supported by its cited passage: '{c['claim'][:120]}'")
        if not why:
            why.append("the evidence does not clearly state this answer")
        return head + "\n  " + "\n  ".join(why[:4]) + "\n  Find better evidence (other words, exact table, the right period), then answer again, or decline."

    def finish(self, st: AgentState) -> dict:
        if st["attempts"]:
            r = gate_finish(st["question"], st["attempts"])
        else:
            r = {"query": st["question"], "status": "declined_by_agent" if st["pending"].get("action") == "decline" else "abstained", "score": 0.0, "dropped": [], "stages": [], "searched": [],
                 "answer": "I cannot answer this from the documents. " + (st["pending"].get("query") or st["pending"].get("thought", ""))}
        last = st["attempts"][-1][0] if st["attempts"] else None
        r.update({"trace": st["trace"], "ledger": st["ws"].ledger, "computed": st["ws"].computed,
                  "evidence": [{"id": f"E{i}", **{k: p.get(k) for k in ("chunk_id", "publisher", "published", "doc_type", "reported_period", "page")}}
                               for i, p in enumerate(st["ws"].pool, 1)],
                  "answer_evidence_ids": last["evidence_ids"] if last else [], "n_tool_steps": st["n_tools"], "n_answers": len(st["attempts"])})
        return {"result": r}

    def decline(self, st: AgentState) -> dict:
        a = st["pending"]
        step = {"step": len(st["trace"]) + 1, "thought": a.get("thought", ""), "action": "decline", "args": {"query": a.get("query", "")},
                "observation": "declined", "seconds": a.get("_seconds", 0)}
        return {"trace": st["trace"] + [step]}

    # ------------------------------------------------------------------ graph
    @staticmethod
    def _after_plan(st: AgentState) -> str:
        a = st["pending"]["action"]
        return "act" if a in TOOLS else "write_and_check" if a == "answer" else "decline"

    @staticmethod
    def _after_warm(st: AgentState) -> str:
        return "plan" if st["attempts"][-1][1]["action"] == "retry" else "finish"

    @staticmethod
    def _after_check(st: AgentState) -> str:
        if st["trace"][-1]["observation"].startswith("There is no "):          # answer refused (no evidence / no new work)
            # budget used up -> stop (bug fix 2026-12-13: a forced answer was refused again and again until LangGraph's recursion limit)
            return "finish" if st["n_tools"] >= MAX_TOOL_STEPS else "plan"
        if not st["attempts"]:
            return "plan"
        return "plan" if st["attempts"][-1][1]["action"] == "retry" else "finish"

    def _build(self):
        g = StateGraph(AgentState)
        for n, f in (("plan", self.plan), ("act", self.act), ("write_and_check", self.write_and_check), ("decline", self.decline), ("finish", self.finish)):
            g.add_node(n, f)
        if self.runner is not None:
            g.add_node("warm_start", self.warm_start)
            g.add_edge(START, "warm_start")
            g.add_conditional_edges("warm_start", self._after_warm, {"plan": "plan", "finish": "finish"})
        else:
            g.add_edge(START, "plan")
        g.add_conditional_edges("plan", self._after_plan, {"act": "act", "write_and_check": "write_and_check", "decline": "decline"})
        g.add_edge("act", "plan")
        g.add_conditional_edges("write_and_check", self._after_check, {"plan": "plan", "finish": "finish"})
        g.add_edge("decline", "finish")
        g.add_edge("finish", END)
        return g.compile()

    def run(self, question: str, on_step=None) -> dict:
        """Run the graph. on_step(step dict) is called after every new trace step (the app shows them live)."""
        t0 = time.perf_counter()
        init = {"question": question, "ws": Workspace(), "trace": [], "attempts": [], "n_tools": 0, "pending": {}, "pool_ids": []}
        cfg = {"recursion_limit": 4 * (MAX_TOOL_STEPS + MAX_ANSWERS) + 10}
        if on_step is None:
            st = self.graph.invoke(init, cfg)
        else:
            seen = 0
            for st in self.graph.stream(init, cfg, stream_mode="values"):   # the full state after every node
                for t in st.get("trace", [])[seen:]:
                    on_step(t)
                seen = len(st.get("trace", []))
        r = st["result"]
        r["seconds"] = round(time.perf_counter() - t0, 1)
        return r


def format_trace(r: dict) -> str:
    out = []
    for t in r["trace"]:
        args = ", ".join(f"{k}={v!r}" for k, v in t["args"].items())
        out.append(f"[{t['step']}] THINK: {t['thought']}\n    DO: {t['action']}({args})  ({t['seconds']}s)\n    SEE: " + t["observation"].replace("\n", "\n         "))
    out.append(f"\n[{r['status'].upper()}] P(correct) = {r['score']:.2f}\n{r['answer']}")
    return "\n".join(out)


def dumps(r: dict) -> str:
    """JSON of a result without internal objects (passages' full text stays out)."""
    def clean(x):
        if isinstance(x, dict):
            return {k: clean(v) for k, v in x.items() if not k.startswith("_")}
        if isinstance(x, (list, tuple)):
            return [clean(v) for v in x]
        return x
    return json.dumps(clean(r), default=str)
