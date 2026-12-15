"""Oracle-gap check (first step of reports/Improving the TTWO retrieval agent.md): on the calibration-bank questions
that TriGate sends back after the first search, how often is ONLY the fixed second search right, ONLY the agent right,
both, or neither? The "only one right" cases bound what any picker between the two paths could gain.

Setup (fixed before running, 2026-12-13):
  * questions: bank items whose stored stage-1 draft TriGate (balanced) answers with "retry"; a seeded random sample of
    N per LLM, stratified by answerable / unanswerable (bank only; the 69 evaluation questions are not touched)
  * fixed second search: the stored stage-2 draft from experiments/trigate_collect.py (same LLM, same bank run)
  * agent: the warm-start agent, started from the SAME stored stage-1 draft (its passages are rebuilt from chunk ids;
    the stage-1 computed values were not stored, so the agent starts without them), "answer removed" items hide the
    same chunks as in the bank run
  * grading: ttwo.gate.grading.grade (automatic, same as the bank); an unanswerable item counts as right only when
    the path shows no answer
Two views are counted: DRAFT (the path's last draft, before TriGate) = what a perfect picker could choose, and
SHOWN (after TriGate) = what the user would see.
Usage: python experiments/agent_bank_check.py --llm gemma3:12b [--n 160] [--score-only]
"""
from __future__ import annotations

import argparse
import json
import random
import sys
import time
from collections import Counter
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).parent))

BANK = Path("data/train/trigate")
OUT = Path("data/train/agent")


class StoredRunner:
    """Gives the agent the stored stage-1 draft of the current bank item instead of running stage 1 again."""

    def __init__(self, searcher):
        self.s, self.rec = searcher, None

    def stage1(self, q):
        st = dict(self.rec["stages"][0])
        st["_passages"] = [self._p(c) for c in st["passages"] if c in self.s.by_id]
        st["_computed"] = []
        st.setdefault("position", {})      # some stored stages have no position clues (TriGate reads them with .get)
        return st

    def _p(self, cid):
        c = self.s.by_id[cid]
        return {"chunk_id": cid, "title": c["title"], "publisher": c["publisher"], "published": c["published"],
                "doc_type": c.get("doc_type"), "reported_period": c.get("reported_period"), "page": c.get("page"), "text": c["text"]}


def sample(ids_by_kind: dict, n: int, seed: int) -> list[str]:
    total = sum(len(v) for v in ids_by_kind.values())
    rng, out = random.Random(seed), []
    for k in sorted(ids_by_kind):
        v = sorted(ids_by_kind[k])
        out += rng.sample(v, min(len(v), round(n * len(v) / total)))
    return sorted(out)


def load_gate(tag):
    from ttwo.gate.trigate import TriGate
    g = TriGate.load(BANK.parent.parent.parent / f"models/trigate/gate_{tag}.json")
    m = g.meta["modes"]["balanced"]
    g.hi1, g.hi2 = m["hi1"], m["hi2"]
    g.lo = min(g.lo, m["hi1"])
    return g


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--llm", required=True); ap.add_argument("--n", type=int, default=160); ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--score-only", action="store_true")
    a = ap.parse_args()
    tag = a.llm.replace(":", "")
    bank = {b["id"]: b for b in map(json.loads, (BANK / "bank.jsonl").read_text().splitlines())}
    runs = {r["id"]: r for r in map(json.loads, (BANK / f"runs_bank_{tag}.jsonl").read_text().splitlines()) if r["id"] in bank}
    gate = load_gate(tag)
    retry = {"answerable": [], "unanswerable": []}
    for i, r in runs.items():
        if gate.decide(r["stages"][0])["action"] == "retry":
            retry["answerable" if bank[i].get("gold") else "unanswerable"].append(i)   # sampling strata (removed items fall in "answerable" here; kept as frozen)
    ids = sample(retry, a.n, a.seed)
    out = OUT / f"bankcheck_{tag}.jsonl"
    done = {json.loads(l)["id"] for l in out.read_text().splitlines()} if out.exists() else set()
    if not a.score_only and len(done) < len(ids):
        from trigate_collect import hidden_chunks
        from ttwo.agent.agent import InvestigatorAgent, dumps
        from ttwo.gate.ask import GatedPipeline
        from ttwo.gate.grading import grade
        gp = GatedPipeline(a.llm, mode="balanced")
        p = gp.runner.p
        runner = StoredRunner(p.s)
        ag = InvestigatorAgent(p.llm, p.s, p.inv, p.ver, gp.gate, nli=getattr(p.ver, "nli", None), runner=runner)
        t0 = time.time()
        for n, i in enumerate(ids, 1):
            if i in done:
                continue
            it, rec = bank[i], runs[i]
            runner.rec = rec
            p.s.hidden = hidden_chunks(p.s, it) if it.get("removed") else set()
            r = ag.run(it["query"])
            p.s.hidden = set()
            assert r["stages"][0][1]["action"] == "retry", "stored stage-1 decision must be retry"
            s2, d2 = rec["stages"][1], gp.gate.decide(rec["stages"][1])
            agent_draft = r["stages"][1][0]["answer"] if len(r["stages"]) > 1 else None
            row = {"id": i, "stratum": it["stratum"], "answerable": bool(it.get("gold")) and not it.get("removed"), "removed": bool(it.get("removed")),
                   "fixed_draft": s2["answer"], "fixed_draft_correct": bool(s2["grade"] and s2["grade"]["correct"]),
                   "fixed_score": round(d2["score"], 3), "fixed_shown": d2["action"] == "accept",
                   "agent_draft": agent_draft, "agent_draft_correct": bool(agent_draft and it.get("gold") and grade(it, agent_draft)["correct"]),
                   "agent_score": round(r["stages"][1][1]["score"], 3) if len(r["stages"]) > 1 else None,
                   "agent_status": r["status"], "agent_shown": r["status"] in ("answered", "answered_after_retry"),
                   "actions": [t["action"] for t in r["trace"]], "seconds": r["seconds"],
                   # the agent's stage-2 draft with all TriGate clues, so a checker can later be refit on agent drafts
                   "agent_stage": {k: v for k, v in r["stages"][1][0].items() if not k.startswith("_")} if len(r["stages"]) > 1 else None}
            with out.open("a") as f:
                f.write(json.dumps(row, default=float) + "\n")
            print(f"{n}/{len(ids)} {i} {it['stratum']:11s} fixed {'R' if row['fixed_draft_correct'] else '-'} agent {'R' if row['agent_draft_correct'] else '-'} "
                  f"{r['status']:22s} {r['seconds']:5.1f}s ({(time.time() - t0) / max(1, n - len(done)):.0f}s avg)", flush=True)
    rows = [json.loads(l) for l in out.read_text().splitlines() if json.loads(l)["id"] in set(ids)]
    summarise(rows, a, tag, len(retry["answerable"]), len(retry["unanswerable"]))
    return 0


def four(rows, f, g):
    c = Counter((f(r), g(r)) for r in rows)
    return {"both": c[(True, True)], "only_fixed": c[(True, False)], "only_agent": c[(False, True)], "neither": c[(False, False)]}


def boot(rows, stat, B=10000, seed=0):
    rng = np.random.default_rng(seed)
    v = [stat([rows[j] for j in rng.integers(0, len(rows), len(rows))]) for _ in range(B)]
    return [round(float(np.percentile(v, 2.5)), 3), round(float(np.percentile(v, 97.5)), 3)]


def summarise(rows, a, tag, n_ans, n_un):
    # fix 2026-12-13: "answer removed" items are UNanswerable (the evidence is hidden; right move = decline), as in
    # trigate_eval.py. The first summary counted them as answerable because the row flag ignored "removed".
    for r in rows:
        r["answerable"] = r["answerable"] and not r["removed"]
    A = [r for r in rows if r["answerable"]]
    U = [r for r in rows if not r["answerable"]]
    right_shown = lambda r, side: (r[f"{side}_shown"] and r[f"{side}_draft_correct"]) if r["answerable"] else not r[f"{side}_shown"]
    gap = lambda rs: (sum(r["fixed_draft_correct"] != r["agent_draft_correct"] for r in rs) / len(rs)) if rs else 0
    best = lambda rs: (sum(r["fixed_draft_correct"] or r["agent_draft_correct"] for r in rs) - max(sum(r["fixed_draft_correct"] for r in rs), sum(r["agent_draft_correct"] for r in rs))) / len(rs) if rs else 0
    pick = lambda r: r["agent_draft_correct"] if (r["agent_score"] or -1) > r["fixed_score"] else r["fixed_draft_correct"]
    res = {
        "label": "bank (automatic labels), NOT the evaluation questions", "llm": a.llm, "seed": a.seed,
        "population_retry": {"answerable": n_ans, "unanswerable": n_un}, "sample": {"answerable": len(A), "unanswerable": len(U)},
        "answerable_draft": four(A, lambda r: r["fixed_draft_correct"], lambda r: r["agent_draft_correct"]),
        "answerable_shown": four(A, lambda r: right_shown(r, "fixed"), lambda r: right_shown(r, "agent")),
        "unanswerable_declined": four(U, lambda r: not r["fixed_shown"], lambda r: not r["agent_shown"]),
        "answerable_rates": {
            "fixed_draft_correct": round(sum(r["fixed_draft_correct"] for r in A) / len(A), 3),
            "agent_draft_correct": round(sum(r["agent_draft_correct"] for r in A) / len(A), 3),
            "either_correct (perfect picker)": round(sum(r["fixed_draft_correct"] or r["agent_draft_correct"] for r in A) / len(A), 3),
            "pick_by_trigate_score (indicative: gate fitted on this bank)": round(sum(pick(r) for r in A) / len(A), 3),
            "disagreement_rate": round(gap(A), 3), "disagreement_rate_ci95": boot(A, gap),
            "perfect_picker_gain_over_best_single": round(best(A), 3), "perfect_picker_gain_ci95": boot(A, best)},
        "agent_status": dict(Counter(r["agent_status"] for r in rows)), "agent_actions": dict(Counter(x for r in rows for x in r["actions"])),
        "median_agent_seconds": float(np.median([r["seconds"] for r in rows])) if rows else None,
    }
    Path(f"experiments/results/agent_bankcheck_{tag}.json").write_text(json.dumps(res, indent=1))
    print(json.dumps(res, indent=1))


if __name__ == "__main__":
    raise SystemExit(main())
