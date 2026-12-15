"""Record what every phase outputs for ONE real question, in both answer modes (pipeline and agent).
The query-flow diagram (make_query_flow.py) is drawn from this file, so its example outputs are real, not invented.
Run (Ollama on TTWO_OLLAMA_URL):  python docs/architecture/capture_flow_example.py
"""
from __future__ import annotations

import json
import sys
import time
from pathlib import Path

from ttwo.agent.ask import build_agent
from ttwo.gate.ask import GatedPipeline
from ttwo.reasoning.decompose import decompose
from ttwo.retrieval import router
from ttwo.retrieval.temporal import parse_query_time

Q = sys.argv[1] if len(sys.argv) > 1 else "When was GTA VI released?"
LLM = "gemma3:12b"


def main() -> None:
    g = GatedPipeline(LLM)
    s = g.runner.p.s
    plan = router.plan(Q, s.matcher)
    t = parse_query_time(Q)
    res = s.search(Q, "auto", 6)
    out = {"question": Q, "llm": LLM, "snapshot": s.snapshot_id,
           "router": {"features": plan.features, "weights": res["weights"], "reasons": res["reasons"],
                      "entities": res["entities"], "metrics": res["metrics"]},
           "time": {"empty": t.empty(), "latest": t.latest, "timeline": t.timeline},
           "decomposition": decompose(Q, s.matcher).pattern,
           "top6": [{"rank": r["rank"], "publisher": r["publisher"], "date": r["published"][:10], "from": r["from"],
                     "text": r["text"][:160]} for r in res["results"]]}
    t0 = time.perf_counter()
    r = g.answer(Q)
    out["pipeline"] = {"status": r["status"], "score": r["score"], "answer": r["answer"], "seconds": round(time.perf_counter() - t0, 1),
                       "stages": [{"stage": st["stage"], "action": d["action"], "score": round(d["score"], 3),
                                   "draft": st["answer"], "passages": [f"{p['publisher']} {p['published'][:10]}" for p in st["_passages"]],
                                   "checks": {k: st["features"][k] for k in ("rule_frac", "period_ok", "ans_self", "core_entail")}
                                   if st["features"] else None} for st, d in r["stages"]]}
    t0 = time.perf_counter()
    a = build_agent(LLM).run(Q)
    out["agent"] = {"status": a["status"], "score": a.get("score"), "answer": a["answer"], "seconds": round(time.perf_counter() - t0, 1),
                    "trace": [{k: (v if k != "observation" else v[:600]) for k, v in st.items()} for st in a["trace"]]}
    p = Path(__file__).with_name(sys.argv[2] if len(sys.argv) > 2 else "flow_example.json")
    p.write_text(json.dumps(out, indent=1, default=str))
    print(p)


if __name__ == "__main__":
    main()
