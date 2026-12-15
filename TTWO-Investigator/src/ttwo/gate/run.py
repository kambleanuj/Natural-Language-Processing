"""TriGate: produce both stages (draft, retry) with all clues for one question. No decision is taken here."""
from __future__ import annotations

import time

from ttwo.gate.signals import answer_signals, is_insufficient, position_signals, targeted_passages
from ttwo.generation.answer import generate_answer


class StageRunner:
    def __init__(self, pipe, picker=None):
        self.p, self.s, self.llm, self.ver = pipe, pipe.s, pipe.llm, pipe.ver
        # picker: ttwo.retrieval.poolrank.PoolRank. Given -> the second stage's passages are the picker's top 8 from the
        # pooled results of all retrievers (docs/PoolRank_results.md); None -> the fixed targeted second search.
        self.picker = picker

    def stage1(self, query: str) -> dict:
        t0 = time.perf_counter()
        ps, computed, inv = self.p._passages_round1(query)
        return self._finish(query, ps, computed, t0, 1, inv, None)

    def stage2(self, query: str, s1: dict) -> dict:
        t0 = time.perf_counter()
        if self.picker is not None:
            from ttwo.retrieval.poolrank import as_passage
            ids, _ = self.picker.select(self.s, query, [p["chunk_id"] for p in s1["_passages"]])
            ps = [as_passage(self.s, c) for c in ids]
        else:
            ps = targeted_passages(self.s, query, s1["features"]["claims"] if s1["features"] else [], s1["_passages"])
        return self._finish(query, ps, s1["_computed"], t0, 2, None, s1)

    def _finish(self, query, ps, computed, t0, stage, inv, prev) -> dict:
        g = generate_answer(self.llm, query, ps, computed)
        t1 = time.perf_counter()
        ins = is_insufficient(g["text"])
        f = None if ins else answer_signals(self.s, self.ver, self.llm, query, g["text"], self.s.search(query, "auto", 6), ps)
        st = {"stage": stage, "answer": g["text"], "insufficient": ins, "features": f, "passages": [p["chunk_id"] for p in ps],
                "draft_seconds": round(t1 - t0, 2), "check_seconds": round(time.perf_counter() - t1, 2),
                "_passages": ps, "_computed": computed, "_inv": inv}
        st["position"] = position_signals(query, st, ps, prev)
        return st


def public(stage: dict) -> dict:
    return {k: v for k, v in stage.items() if not k.startswith("_")}
