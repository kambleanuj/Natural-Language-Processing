"""Section D: does decomposition retrieve the COMBINED evidence better than one search?

For every question with 2+ evidence items: single-shot = top-10 of the router ("auto");
multi-step = the sub-questions' results interleaved round-robin, also cut at 10 (same budget),
plus the uncut union (up to 10 per step). Metrics: EvidenceCoverage@10 and AllEvidence@10 (all
evidence items retrieved). Same safeguards as the retrieval evaluation (drafts only with
--allow-draft and only on dev; test only after Anuj's check).
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

from ttwo.evaluation import stats
from ttwo.evaluation.retrieval_metrics import all_evidence_at_k, evidence_coverage_at_k
from ttwo.reasoning.decompose import decompose
from ttwo.retrieval.search import Searcher

CF = "chunks_w200_o40.jsonl"


def interleave(lists: list[list[str]], k: int) -> list[str]:
    out, i = [], 0
    while len(out) < k and any(i < len(l) for l in lists):
        for l in lists:
            if i < len(l) and l[i] not in out:
                out.append(l[i])
                if len(out) == k:
                    break
        i += 1
    return out


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--queries", type=Path, default=Path("eval/drafts/queries_draft.jsonl"))
    ap.add_argument("--split", choices=["dev", "test"], required=True)
    ap.add_argument("--allow-draft", action="store_true")
    a = ap.parse_args()
    qs = [json.loads(l) for l in a.queries.read_text().splitlines()]
    draft = any(q.get("status") != "checked" for q in qs)
    if draft and (not a.allow_draft or a.split == "test"):
        print("REFUSED: draft queries only with --allow-draft and only on the dev split")
        return 2
    s = Searcher()
    sel = [q for q in qs if q["split"] == a.split and q["answerable"] and len(q["evidence"]) >= 2]
    rows = []
    for q in sel:
        groups = [set(e["chunks"][CF]) for e in q["evidence"] if e["chunks"][CF]]
        single = [r["chunk_id"] for r in s.search(q["query"], "auto", 10)["results"]]
        d = decompose(q["query"], s.matcher)
        per_step = [[r["chunk_id"] for r in s.search(sq.text.replace("{OWNER}", "Take-Two"), "auto", 10)["results"]]
                    for sq in d.subqueries]
        multi10 = interleave(per_step, 10)
        union = interleave(per_step, 10 * len(per_step))
        rows.append({"id": q["id"], "type": q["type"], "pattern": d.pattern, "n_steps": len(d.subqueries), "n_evidence": len(groups),
                     "single_cov": evidence_coverage_at_k(single, groups, 10), "single_all": all_evidence_at_k(single, groups, 10),
                     "multi10_cov": evidence_coverage_at_k(multi10, groups, 10), "multi10_all": all_evidence_at_k(multi10, groups, 10),
                     "union_cov": evidence_coverage_at_k(union, groups, len(union)), "union_all": all_evidence_at_k(union, groups, len(union))})
    label = "DRAFT pipeline check - queries not verified, NOT a result" if draft else "result"
    print(label, f"| split={a.split} questions with 2+ evidence items: {len(rows)}")
    for r in rows:
        print(f"  {r['id']} {r['type']:<13} {r['pattern']:<16} steps {r['n_steps']}  coverage single {r['single_cov']:.2f} -> "
              f"multi@10 {r['multi10_cov']:.2f} (union {r['union_cov']:.2f})   all-evidence {r['single_all']:.0f} -> {r['multi10_all']:.0f}")
    summ = {m: stats.bootstrap_ci([r[m] for r in rows]) for m in ("single_cov", "multi10_cov", "union_cov", "single_all", "multi10_all", "union_all")}
    print({k: (v["mean"], v["lo"], v["hi"]) for k, v in summ.items()})
    multi_only = [r for r in rows if r["n_steps"] > 1]
    if multi_only:
        print(f"only questions that were actually decomposed ({len(multi_only)}): all-evidence single "
              f"{sum(r['single_all'] for r in multi_only)}/{len(multi_only)} -> multi@10 {sum(r['multi10_all'] for r in multi_only)}/{len(multi_only)}")
    Path(f"experiments/results/{'DRAFT_' if draft else ''}d_multistep_{a.split}.json").write_text(
        json.dumps({"label": label, "rows": rows, "summary": summ}, indent=1))
    return 0


if __name__ == "__main__":
    sys.exit(main())
