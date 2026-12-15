"""Ask one question through TriGate and show why it was accepted, re-searched or declined.

  python -m ttwo.gate.ask "What was Take-Two's goodwill as of March 31, 2025?" --llm gemma3:4b [--mode strict]
Needs models/trigate/gate_<llm>.json (made by experiments/trigate_eval.py).
"""
from __future__ import annotations

import argparse
from pathlib import Path

from ttwo.gate.graph import build_graph, run_graph
from ttwo.gate.run import StageRunner
from ttwo.gate.trigate import TriGate


class GatedPipeline:
    """Same idea as ttwo.pipeline.Pipeline, with TriGate as the decision maker (this is what the app calls)."""

    def __init__(self, llm_name: str = "gemma3:12b", searcher=None, nli=None, mode: str | None = None, poolrank: bool = False):
        from ttwo.generation.llm import OllamaLLM
        from ttwo.nlu.nli import NLIModel
        from ttwo.pipeline import Pipeline
        from ttwo.retrieval.search import Searcher
        path = Path(f"models/trigate/gate_{llm_name.replace(':', '')}.json")
        if not path.exists():
            raise FileNotFoundError(f"{path} missing: a gate is calibrated per LLM; run experiments/trigate_eval.py --llm {llm_name}")
        self.gate = TriGate.load(path)
        # balanced (default, threshold 0.5) or strict (Learn-then-Test certified); chosen on the bank, see docs/TriGate_results.md
        self.mode = mode or self.gate.meta.get("default_mode", "strict")
        if self.mode in self.gate.meta.get("modes", {}):
            m = self.gate.meta["modes"][self.mode]
            self.gate.hi1, self.gate.hi2 = m["hi1"], m["hi2"]
            self.gate.lo = min(self.gate.lo, m["hi1"])
        picker = None
        if poolrank:
            from ttwo.retrieval.poolrank import load_for
            picker = load_for(llm_name)
            if picker is None:
                raise FileNotFoundError(f"models/poolrank/poolrank_{llm_name.replace(':', '')}.json missing: run experiments/poolrank_eval.py")
        self.runner = StageRunner(Pipeline(searcher or Searcher(), OllamaLLM(llm_name), nli or NLIModel()), picker)
        # the search -> check -> (search again) -> answer/decline loop runs as a LangGraph state graph (ttwo.gate.graph)
        self.graph = build_graph(self.gate, self.runner)

    def answer(self, query: str, on_stage=None) -> dict:
        return run_graph(self.graph, query, on_stage)


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("question"); ap.add_argument("--llm", default="gemma3:12b")
    ap.add_argument("--mode", choices=["balanced", "strict"], default=None)
    ap.add_argument("--poolrank", action="store_true", help="second search = learned PoolRank picker instead of the fixed targeted search")
    a = ap.parse_args()
    g = GatedPipeline(a.llm, mode=a.mode, poolrank=a.poolrank)
    r = g.answer(a.question)
    print(f"\n[{r['status'].upper()}]  P(correct) = {r['score']:.2f}   (needed: {g.gate.hi1} first search / {g.gate.hi2} second)\n{r['answer']}")
    for st, d in r["stages"]:
        print(f"  search {st['stage']}: {d['action']}, score {d['score']:.2f}, {st['draft_seconds'] + st['check_seconds']:.1f}s | draft: {st['answer'][:110]!r}")
        if st["features"]:
            f, p = st["features"], st["position"]
            print(f"     rules {f['rule_frac']:.0%} ok | column {'right' if p['col_ok'] else 'WRONG' if p['col_bad'] else 'n/a'} | period in evidence {bool(f['period_ok'])} | "
                  f"self-check log-odds {f['ans_self']:+.1f} | agrees with first search {bool(p['agree_prev']) if st['stage'] == 2 else 'n/a'}")
    for x in r["dropped"]:
        print("  removed (unsupported):", x)
    last = r["stages"][-1][0]
    for i, p in enumerate(last["_passages"], 1):
        print(f"  [{i}] {p['publisher']}, {p['published'][:10]}, {p.get('doc_type')}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
