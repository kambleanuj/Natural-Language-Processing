"""Where do the "neither right" bank questions fail: SEARCH (no passage with the answer reached the writer) or
WRITER (such a passage was in the prompt, but the draft is still wrong)?

Uses the rows of experiments/agent_bank_check.py (bank only, NOT the 69 evaluation questions) and the stored drafts.
"Gold passage" = a chunk that prints the gold answer string (same rule the bank uses to hide answers,
trigate_collect.hidden_chunks), plus the source passage for qa items. Approximate: a short number such as "171.2" can
also match an unrelated chunk, so "gold present" is an upper bound.
Also measures how far down each retriever's ranking the first gold passage sits (rank <= 6, 12, 20, 40), to see
whether a larger, pooled set of passages could contain the answer.
Usage: python experiments/evidence_diagnosis.py
"""
from __future__ import annotations

import json
from collections import Counter
from pathlib import Path

from trigate_collect import hidden_chunks
from ttwo.retrieval.search import Searcher

BANK = Path("data/train/trigate")
KS = (6, 12, 20, 40)


def main() -> int:
    s = Searcher()
    bank = {b["id"]: b for b in map(json.loads, (BANK / "bank.jsonl").read_text().splitlines())}
    res, rank_cache = {}, {}
    for tag in ("gemma34b", "gemma312b"):
        runs = {r["id"]: r for r in map(json.loads, (BANK / f"runs_bank_{tag}.jsonl").read_text().splitlines())}
        rows = [r for r in map(json.loads, Path(f"data/train/agent/bankcheck_{tag}.jsonl").read_text().splitlines()) if r["answerable"] and not r["removed"]]
        per, cases = [], Counter()
        for r in rows:
            it, st = bank[r["id"]], runs[r["id"]]["stages"]
            gold = hidden_chunks(s, it)
            p1, p2 = set(st[0]["passages"]), set(st[1]["passages"])
            pa = set((r.get("agent_stage") or {}).get("passages") or [])
            if r["id"] not in rank_cache:
                rk = {}
                for strat in ("auto", "hybrid", "bm25", "dense"):
                    ids = [x["chunk_id"] for x in s.search(it["query"], strat, max(KS))["results"]]
                    rk[strat] = next((i + 1 for i, c in enumerate(ids) if c in gold), None)
                rank_cache[r["id"]] = rk
            d = {"id": r["id"], "stratum": r["stratum"], "n_gold_chunks": len(gold),
                 "in_s1": bool(gold & p1), "in_fixed": bool(gold & p2), "in_agent": bool(gold & pa),
                 "fixed_ok": r["fixed_draft_correct"], "agent_ok": r["agent_draft_correct"], "rank": rank_cache[r["id"]]}
            seen = d["in_s1"] or d["in_fixed"] or d["in_agent"]
            if not (d["fixed_ok"] or d["agent_ok"]):
                cases["neither: no gold chunk in corpus" if not gold else
                      "neither: WRITER miss (gold passage was in a prompt)" if (d["in_fixed"] or d["in_agent"]) else
                      "neither: SEARCH miss (no prompt had a gold passage)"] += 1
            d["seen_any"] = seen
            per.append(d)
        n = len(per)
        best = lambda d: min([v for v in d["rank"].values() if v] or [999])
        res[tag] = {
            "label": "bank (automatic labels), NOT the evaluation questions", "answerable_rows": n,
            "gold_in_stage1_prompt": sum(d["in_s1"] for d in per), "gold_in_fixed_prompt": sum(d["in_fixed"] for d in per),
            "gold_in_agent_prompt": sum(d["in_agent"] for d in per),
            "gold_in_any_prompt": sum(d["in_fixed"] or d["in_agent"] or d["in_s1"] for d in per),
            "fixed_correct_when_gold_in_its_prompt": f"{sum(d['fixed_ok'] for d in per if d['in_fixed'])}/{sum(d['in_fixed'] for d in per)}",
            "fixed_correct_when_gold_not_in_its_prompt": f"{sum(d['fixed_ok'] for d in per if not d['in_fixed'])}/{sum(not d['in_fixed'] for d in per)}",
            "agent_correct_when_gold_in_its_prompt": f"{sum(d['agent_ok'] for d in per if d['in_agent'])}/{sum(d['in_agent'] for d in per)}",
            "neither_cases": dict(cases),
            "gold_rank_within_k_any_retriever": {k: sum(best(d) <= k for d in per) for k in KS},
            "gold_rank_within_k_by_retriever": {strat: {k: sum((d["rank"][strat] or 999) <= k for d in per) for k in KS}
                                                for strat in ("auto", "hybrid", "bm25", "dense")},
            "by_stratum": {st: {"n": sum(d["stratum"] == st for d in per),
                                "gold_in_any_prompt": sum(d["seen_any"] for d in per if d["stratum"] == st)}
                           for st in sorted({d["stratum"] for d in per})},
        }
        Path(f"data/train/agent/evidence_diag_{tag}.jsonl").write_text("".join(json.dumps(d) + "\n" for d in per))
    Path("experiments/results/evidence_diagnosis.json").write_text(json.dumps(res, indent=1))
    print(json.dumps(res, indent=1))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
