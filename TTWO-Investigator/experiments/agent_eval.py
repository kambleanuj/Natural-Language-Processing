"""Investigator agent vs the fixed TriGate pipeline on the checked questions (dev or test).

The agent runs live (resumable: one JSON line per question in data/train/agent/runs_<split>_<llm>.jsonl).
The pipeline numbers are replayed from trigate_test.py's saved rows (same questions, same LLM, same gate, balanced mode).
Metrics: the automatic proxies of h_end_to_end_eval.py (decline counts 0), plus precision among shown answers.
Agent settings (MAX_TOOL_STEPS 6, MAX_ANSWERS 2, prompt in ttwo.agent.agent) were frozen after the dev run and before test.
HONESTY: the test run is a later look at the test set (see docs/Agent_results.md).
PoolRank (added 2026-12-13): --poolrank gives the second stage PoolRank's passages (agent: seeds its workspace on a retry);
--system pipeline runs the TriGate pipeline live instead of the agent (to measure pipeline + PoolRank).
Usage: python experiments/agent_eval.py --llm gemma3:12b --split dev [--warm] [--poolrank] [--system pipeline]
"""
from __future__ import annotations

import argparse
import json
import os
import sys
from collections import Counter
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent))
from h_end_to_end_eval import score, summary  # noqa: E402

REFUSE = "I cannot answer this from the documents."


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--llm", required=True); ap.add_argument("--split", choices=["dev", "test"], required=True)
    ap.add_argument("--score-only", action="store_true")
    ap.add_argument("--warm", action="store_true", help="warm start: pipeline's first stage, agent only after a TriGate retry")
    ap.add_argument("--poolrank", action="store_true", help="second stage / retry evidence from the learned PoolRank picker")
    ap.add_argument("--system", choices=["agent", "pipeline"], default="agent")
    a = ap.parse_args()
    tag = a.llm.replace(":", "")
    suffix = ("_pipeline" if a.system == "pipeline" else "_warm" if a.warm else "") + ("_poolrank" if a.poolrank else "") \
        + ("" if os.environ.get("TTWO_NO_RECENCY") == "1" else "_recency")   # 2026-12-14: newest-source-wins fix on by default
    qs = {q["id"]: q for q in map(json.loads, Path("eval/drafts/queries_draft.jsonl").read_text().splitlines()) if q["split"] == a.split}
    out = Path(f"data/train/agent/runs_{a.split}_{tag}{suffix}.jsonl"); out.parent.mkdir(parents=True, exist_ok=True)
    done = {json.loads(l)["id"] for l in out.read_text().splitlines()} if out.exists() else set()
    if not a.score_only and len(done) < len(qs):
        import time
        from ttwo.agent.agent import dumps
        if a.system == "pipeline":
            from ttwo.gate.ask import GatedPipeline
            gp = GatedPipeline(a.llm, mode="balanced", poolrank=a.poolrank)

            def run(question):
                t0 = time.perf_counter()
                r = gp.answer(question)
                r.update(seconds=round(time.perf_counter() - t0, 1), n_tool_steps=0, n_answers=len(r["stages"]),
                         trace=[{"action": f"stage{st['stage']}"} for st, _ in r["stages"]])
                return r
        else:
            from ttwo.agent.ask import build_agent
            run = build_agent(a.llm, "balanced", warm_start=a.warm, poolrank=a.poolrank).run
        for i, (qid, q) in enumerate(sorted(qs.items()), 1):
            if qid in done:
                continue
            r = run(q["query"])
            with out.open("a") as f:
                f.write(dumps({"id": qid, **r}) + "\n")
            print(f"{i}/{len(qs)} {qid} {r['status']:22s} {r['n_tool_steps']} steps {r['seconds']:5.1f}s | {r['answer'][:90]!r}", flush=True)
    runs = {r["id"]: r for r in map(json.loads, out.read_text().splitlines())}
    rows = []
    for qid, q in sorted(qs.items()):
        r = runs[qid]
        shown = r["status"] in ("answered", "answered_after_retry")
        rows.append({"id": qid, **score(q, r["answer"] if shown else REFUSE, None if shown else "abstained", None, r["seconds"]),
                     "status": r["status"], "tool_steps": r["n_tool_steps"], "answers": r["n_answers"], "actions": [t["action"] for t in r["trace"]]})
    base = json.loads(Path(f"experiments/results/trigate_{a.split}_{tag}.json").read_text())["rows"]
    res = {"agent" if a.system == "agent" else "pipeline (live)": rows, "pipeline: TriGate balanced": base["trigate_fixed_0.5"],
           "pipeline: draft, no gate": base["draft_no_gate"], "pipeline: old verifier + short fix": base["old_rule+short_fix"]}
    warm = Path(f"experiments/results/agent_{a.split}_{tag}_warm.json")
    if suffix != "_warm" and warm.exists():                       # the warm-start agent without PoolRank, for comparison
        res["agent: warm start, no PoolRank"] = json.loads(warm.read_text())["rows"]["agent"]

    def shown_quality(rs):
        A = [r for r in rs if qs[r["id"]]["answerable"]]
        sh = [r for r in A if not r["declined"] and r["number_recall"] is not None]
        return {"answerable_shown": f"{sum(not r['declined'] for r in A)}/{len(A)}", "shown_all_numbers": sum(r["number_recall"] == 1 for r in sh),
                "shown_no_numbers": sum(r["number_recall"] == 0 for r in sh), "mean_number_recall_among_shown": round(sum(r["number_recall"] for r in sh) / len(sh), 3) if sh else None}
    S = {k: {**summary(v, qs), **shown_quality(v)} for k, v in res.items()}
    tools = Counter(x for r in rows for x in r["actions"])
    o = {"warm_start": a.warm, "poolrank": a.poolrank, "system": a.system, "label": "dev" if a.split == "dev" else "LATER LOOK at the test set", "llm": a.llm, "summary": S, "agent_actions": dict(tools),
         "agent_status": dict(Counter(r["status"] for r in rows)), "agent_mean_tool_steps": round(sum(r["tool_steps"] for r in rows) / len(rows), 2), "rows": res}
    Path(f"experiments/results/agent_{a.split}_{tag}{suffix}.json").write_text(json.dumps(o, indent=1, default=str))
    keys = ("number_recall_all", "all_numbers_right", "term_recall_all", "false_abstention_rate", "correct_declines", "median_seconds",
            "answerable_shown", "shown_all_numbers", "shown_no_numbers", "mean_number_recall_among_shown")
    for k, v in S.items():
        print(f"{k:36s}", {x: v.get(x) for x in keys})
    print("agent actions:", dict(tools), "| status:", o["agent_status"], "| mean tool steps:", o["agent_mean_tool_steps"])
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
