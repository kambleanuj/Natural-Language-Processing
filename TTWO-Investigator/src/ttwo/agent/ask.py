"""Ask the investigator agent one question and print every step it took.

  python -m ttwo.agent.ask "How did net bookings change from Q2 FY2026 to Q2 FY2027?" --llm gemma3:12b
Needs Ollama (for 12B on 16 GB use scripts/ollama_lowmem.sh and TTWO_OLLAMA_URL=http://127.0.0.1:11435)
and models/trigate/gate_<llm>.json.
"""
from __future__ import annotations

import argparse

from ttwo.agent.agent import InvestigatorAgent, format_trace


def build_agent(llm_name: str = "gemma3:12b", mode: str | None = None, searcher=None, nli=None, warm_start: bool = True,
                poolrank: bool = False) -> InvestigatorAgent:
    from ttwo.gate.ask import GatedPipeline
    g = GatedPipeline(llm_name, searcher=searcher, nli=nli, mode=mode, poolrank=poolrank)     # loads the gate in the chosen mode + all components
    p = g.runner.p
    return InvestigatorAgent(p.llm, p.s, p.inv, p.ver, g.gate, nli=p.ver.nli if hasattr(p.ver, "nli") else None,
                             runner=g.runner if warm_start else None)


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("question"); ap.add_argument("--llm", default="gemma3:12b")
    ap.add_argument("--mode", choices=["balanced", "strict"], default=None)
    ap.add_argument("--cold", action="store_true", help="no warm start: the planner does every search itself")
    ap.add_argument("--poolrank", action="store_true", help="on a retry, seed the workspace with PoolRank's passages")
    a = ap.parse_args()
    r = build_agent(a.llm, a.mode, warm_start=not a.cold, poolrank=a.poolrank).run(a.question)
    print(format_trace(r))
    ev = {e["id"]: e for e in r["evidence"]}
    for i, n in enumerate(r["answer_evidence_ids"], 1):         # the answer's [i] = the i-th passage given to the writer
        e = ev[f"E{n}"]
        print(f"  [{i}] = E{n}: {e['publisher']}, {e['published']}, {e['doc_type']}")
    print(f"\n{r['n_tool_steps']} tool steps, {r['n_answers']} answer(s), {r['seconds']} s")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
