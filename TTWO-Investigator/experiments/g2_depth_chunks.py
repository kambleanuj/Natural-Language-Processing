"""Section G2: retrieval depth k x chunk size, including a comparison at EQUAL TEXT BUDGET.

Evidence coverage@k for k in {1,3,5,10,20} for both chunk files and three strategies; the token
budget of a result list = sum of the chunks' token counts (what the LLM would have to read).
DRAFT safeguard: dev only while queries are unchecked.
"""
from __future__ import annotations

import json
import statistics
import sys
from pathlib import Path

from ttwo.evaluation.retrieval_metrics import evidence_coverage_at_k, hit_at_k
from ttwo.retrieval.bm25 import tokenize
from ttwo.retrieval.search import Searcher

KS = [1, 3, 5, 10, 20]


def main() -> int:
    import sys
    split = sys.argv[sys.argv.index("--split") + 1] if "--split" in sys.argv else "dev"
    qs = [json.loads(l) for l in Path("eval/drafts/queries_draft.jsonl").read_text().splitlines()]
    if any(q.get("status") != "checked" for q in qs):
        print("DRAFT pipeline check (dev only) - queries not verified, NOT a result")
    dev = [q for q in qs if q["split"] == split and q["answerable"] and q["evidence"]]
    prefix = "" if all(q.get("status") == "checked" for q in qs) else "DRAFT_"
    suffix = "_test" if split == "test" else ""
    out = {}
    for cf in ("chunks_w200_o40", "chunks_w400_o60"):
        s = Searcher(chunk_file=cf + ".jsonl")
        ntok = {c["chunk_id"]: len(tokenize(c["text"], drop_stopwords=False)) for c in s.chunks}
        for strat in ("bm25", "dense", "auto"):
            rows = []
            for q in dev:
                groups = [set(e["chunks"][cf + ".jsonl"]) for e in q["evidence"] if e["chunks"][cf + ".jsonl"]]
                ranked = [r["chunk_id"] for r in s.search(q["query"], strat, max(KS))["results"]]
                rows.append({k: (evidence_coverage_at_k(ranked, groups, k), hit_at_k(ranked, set().union(*groups), k),
                                 sum(ntok[c] for c in ranked[:k])) for k in KS})
            out[f"{cf}|{strat}"] = {k: {"coverage": round(statistics.mean(r[k][0] for r in rows), 3),
                                        "hit": round(statistics.mean(r[k][1] for r in rows), 3),
                                        "tokens_median": statistics.median(r[k][2] for r in rows)} for k in KS}
    print(f"{'chunks|strategy':<24}" + "".join(f"{'k=' + str(k):>22}" for k in KS))
    for key, v in out.items():
        print(f"{key:<24}" + "".join(f"{v[k]['coverage']:.2f} cov / {int(v[k]['tokens_median']):>5} tok" .rjust(22) for k in KS))
    print("\nequal text budget (auto): w200@10 vs w400@5 ->",
          out["chunks_w200_o40|auto"][10], "vs", out["chunks_w400_o60|auto"][5])
    print("                          w200@20 vs w400@10 ->",
          out["chunks_w200_o40|auto"][20], "vs", out["chunks_w400_o60|auto"][10])
    Path(f"experiments/results/{prefix}g2_depth_chunks{suffix}.json").write_text(json.dumps(out, indent=1))
    return 0


if __name__ == "__main__":
    sys.exit(main())
