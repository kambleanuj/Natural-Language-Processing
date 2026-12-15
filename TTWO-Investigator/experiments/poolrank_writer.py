"""PoolRank step 2: does the WRITER answer correctly more often when its second-stage passages come from PoolRank?

Same 160 sent-back bank questions per LLM as experiments/agent_bank_check.py (seed 0; bank only, NOT the 69
evaluation questions). For each one the second stage is redone with PoolRank's 8 passages instead of the fixed
targeted second search; everything else is the same writer, the same TriGate (balanced) and the same automatic grade.
  * answerable questions: PoolRank picks are OUT-OF-FOLD (experiments/poolrank_eval.py, grouped 5-fold), so the
    picker never saw the question's group
  * unanswerable questions (no gold, or gold hidden): the final model (trained on answerable bank questions only),
    with the same hidden chunks as the bank run, so the hidden answer cannot be picked
Caveat (favours the fixed path): stored stage 1 has no computed values, so this stage runs without them.
Usage: python experiments/poolrank_writer.py --llm gemma3:4b [--score-only]
"""
from __future__ import annotations

import argparse
import json
import sys
import time
from collections import Counter
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).parent))
BANK = Path("data/train/trigate")


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--llm", required=True); ap.add_argument("--score-only", action="store_true")
    a = ap.parse_args()
    tag = a.llm.replace(":", "")
    bank = {b["id"]: b for b in map(json.loads, (BANK / "bank.jsonl").read_text().splitlines())}
    runs = {r["id"]: r for r in map(json.loads, (BANK / f"runs_bank_{tag}.jsonl").read_text().splitlines())}
    check = {r["id"]: r for r in map(json.loads, Path(f"data/train/agent/bankcheck_{tag}.jsonl").read_text().splitlines())}
    oof = {r["id"]: r["poolrank_ids"] for r in map(json.loads, Path(f"data/train/agent/poolrank_oof_{tag}.jsonl").read_text().splitlines())}
    out = Path(f"data/train/agent/poolrank_writer_{tag}.jsonl")
    done = {json.loads(l)["id"] for l in out.read_text().splitlines()} if out.exists() else set()
    if not a.score_only and len(done) < len(check):
        from agent_bank_check import StoredRunner, load_gate
        from trigate_collect import hidden_chunks
        from ttwo.gate.ask import GatedPipeline
        from ttwo.gate.grading import grade
        from ttwo.retrieval.poolrank import PoolRank
        gp = GatedPipeline(a.llm, mode="balanced")
        gate, s = load_gate(tag), gp.runner.s
        assert gate.hi1 == gp.gate.hi1 and gate.hi2 == gp.gate.hi2
        final = PoolRank.load(Path(f"models/poolrank/poolrank_{tag}.json"))
        stored = StoredRunner(s)
        t0 = time.time()
        for n, i in enumerate(sorted(check), 1):
            if i in done:
                continue
            it, rec, row = bank[i], runs[i], check[i]
            answerable = bool(it.get("gold")) and not it.get("removed")
            stored.rec = rec
            s.hidden = hidden_chunks(s, it) if it.get("removed") else set()
            s1 = stored.stage1(it["query"])
            picks = oof[i] if answerable else final.select(s, it["query"], s1["passages"])[0]
            st = gp.runner._finish(it["query"], [stored._p(c) for c in picks], [], time.perf_counter(), 2, None, s1)
            s.hidden = set()
            d = gate.decide(st)
            correct = bool(answerable and not st["insufficient"] and grade(it, st["answer"])["correct"])
            rec_out = {"id": i, "stratum": it["stratum"], "answerable": answerable, "picks": picks, "answer": st["answer"],
                       "insufficient": st["insufficient"], "draft_correct": correct, "score": round(d["score"], 3),
                       "shown": d["action"] == "accept", "action": d["action"],
                       "fixed_draft_correct": row["fixed_draft_correct"], "fixed_shown": row["fixed_shown"],
                       "agent_draft_correct": row["agent_draft_correct"], "agent_shown": row["agent_shown"],
                       "seconds": round(st["draft_seconds"] + st["check_seconds"], 1)}
            with out.open("a") as f:
                f.write(json.dumps(rec_out, default=float) + "\n")
            print(f"{n}/{len(check)} {i} {it['stratum']:11s} fixed {'R' if row['fixed_draft_correct'] else '-'} pool {'R' if correct else '-'} "
                  f"{d['action']:7s} {rec_out['seconds']:5.1f}s ({(time.time() - t0) / max(1, n - len(done)):.0f}s avg)", flush=True)
    rows = [json.loads(l) for l in out.read_text().splitlines()]
    summarise(rows, a.llm, tag)
    return 0


def summarise(rows, llm, tag):
    A = [r for r in rows if r["answerable"]]
    U = [r for r in rows if not r["answerable"]]
    rng = np.random.default_rng(0)

    def ci(f):
        v = np.array([f(r) for r in A], dtype=float)
        bs = [v[rng.integers(0, len(v), len(v))].mean() for _ in range(10000)]
        return [round(float(np.percentile(bs, 2.5)), 3), round(float(np.percentile(bs, 97.5)), 3)]

    rate = lambda f, rs: round(sum(f(r) for r in rs) / len(rs), 3) if rs else None
    right_shown = lambda r, p: r[f"{p}shown"] and r[f"{p}draft_correct"]
    res = {"label": "bank (automatic labels), NOT the evaluation questions", "llm": llm, "answerable": len(A), "unanswerable": len(U),
           "draft_correct": {"fixed_second_search": rate(lambda r: r["fixed_draft_correct"], A), "agent": rate(lambda r: r["agent_draft_correct"], A),
                             "poolrank_second_stage": rate(lambda r: r["draft_correct"], A)},
           "draft_gain_poolrank_minus_fixed": rate(lambda r: r["draft_correct"] - r["fixed_draft_correct"], A),
           "draft_gain_ci95": ci(lambda r: r["draft_correct"] - r["fixed_draft_correct"]),
           "draft_pairs": dict(Counter(f"fixed {'R' if r['fixed_draft_correct'] else '-'} / pool {'R' if r['draft_correct'] else '-'}" for r in A)),
           "shown_and_correct": {"fixed_second_search": rate(lambda r: right_shown(r, "fixed_"), A), "agent": rate(lambda r: right_shown(r, "agent_"), A),
                                 "poolrank_second_stage": rate(lambda r: right_shown(r, ""), A)},
           "shown_and_correct_gain_ci95": ci(lambda r: right_shown(r, "") - right_shown(r, "fixed_")),
           "shown_but_wrong (answerable)": {"fixed_second_search": sum(r["fixed_shown"] and not r["fixed_draft_correct"] for r in A),
                                            "poolrank_second_stage": sum(r["shown"] and not r["draft_correct"] for r in A)},
           "unanswerable_declined": {"fixed_second_search": rate(lambda r: not r["fixed_shown"], U), "agent": rate(lambda r: not r["agent_shown"], U),
                                     "poolrank_second_stage": rate(lambda r: not r["shown"], U)},
           "median_seconds_poolrank_stage": float(np.median([r["seconds"] for r in rows])) if rows else None}
    Path(f"experiments/results/poolrank_writer_{tag}.json").write_text(json.dumps(res, indent=1))
    print(json.dumps(res, indent=1))


if __name__ == "__main__":
    raise SystemExit(main())
