"""The LangGraph controller must make exactly the same decisions as the plain-Python controller (answer_text)."""
from __future__ import annotations

import copy
import json
import sys
from pathlib import Path

import pytest

from ttwo.gate.graph import build_graph, run_graph
from ttwo.gate.trigate import TriGate, answer_text

ROOT = Path(__file__).resolve().parents[1]


class ScriptedGate:
    """Decides from a fixed script: {stage number: (action, score)}."""

    def __init__(self, script):
        self.script = script

    def decide(self, st):
        a, s = self.script[st["stage"]]
        return {"action": a, "score": s, **({"text": f"answer {st['stage']}", "dropped": []} if a == "accept" else {})}


class FakeRunner:
    def __init__(self, stages):
        self.stages, self.calls = stages, []

    def stage1(self, q):
        self.calls.append(1); return copy.deepcopy(self.stages[0])

    def stage2(self, q, s1):
        self.calls.append(2); return copy.deepcopy(self.stages[1])


def _stage(k):
    return {"stage": k, "answer": f"draft {k}", "passages": [f"c{k}"]}


def _strip(r):
    return {**r, "stages": [(s["stage"], d["action"], round(d["score"], 9)) for s, d in r["stages"]]}


@pytest.mark.parametrize("script,calls,status", [
    ({1: ("accept", .9), 2: ("accept", .9)}, [1], "answered"),
    ({1: ("retry", .3), 2: ("accept", .8)}, [1, 2], "answered_after_retry"),
    ({1: ("retry", .3), 2: ("abstain", .2)}, [1, 2], "abstained"),
    ({1: ("abstain", .0), 2: ("accept", .9)}, [1], "abstained"),
    ({1: ("retry", .3), 2: ("retry", .4)}, [1, 2], "abstained"),          # a second retry is not allowed
])
def test_all_paths_match(script, calls, status):
    gate = ScriptedGate(script)
    r1 = FakeRunner([_stage(1), _stage(2)])
    old = answer_text(gate, r1, "q") if script[2][0] != "retry" else None
    r2 = FakeRunner([_stage(1), _stage(2)])
    new = run_graph(build_graph(gate, r2), "q")
    assert r2.calls == calls and new["status"] == status
    if old is not None:
        assert _strip(old) == _strip(new) and r1.calls == r2.calls


@pytest.mark.skipif(not (ROOT / "models/trigate/gate_gemma34b.json").exists(), reason="needs local gates and stored runs (not published)")
@pytest.mark.parametrize("tag", ["gemma34b", "gemma312b"])
def test_replay_real_runs_identical(tag):
    sys.path.insert(0, str(ROOT / "experiments"))
    from trigate_eval import add_positions, chunk_map  # noqa: E402
    import os
    os.chdir(ROOT)
    chunks = chunk_map()
    n = 0
    for mode in ("balanced", "strict"):
        gate = TriGate.load(ROOT / f"models/trigate/gate_{tag}.json")
        m = gate.meta["modes"][mode]; gate.hi1, gate.hi2 = m["hi1"], m["hi2"]; gate.lo = min(gate.lo, m["hi1"])
        for split in ("dev", "test"):
            qs = {q["id"]: q for q in map(json.loads, (ROOT / "eval/drafts/queries_draft.jsonl").read_text().splitlines())}
            for line in (ROOT / f"data/train/trigate/runs_{split}_{tag}.jsonl").read_text().splitlines():
                r = json.loads(line)
                add_positions(qs[r["id"]]["query"], r["stages"], chunks)
                old = answer_text(gate, FakeRunner(r["stages"]), qs[r["id"]]["query"])
                new = run_graph(build_graph(gate, FakeRunner(r["stages"])), qs[r["id"]]["query"])
                assert _strip(old) == _strip(new), r["id"]
                n += 1
    assert n == 2 * (19 + 50)
