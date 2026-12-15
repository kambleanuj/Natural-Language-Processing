"""Section B: evaluate retrieval strategies on the evaluation queries.

Safeguards (CLAUDE.md rules 1-3):
  * queries must be checked by Anuj (status "checked"); drafts are refused unless --allow-draft,
    and then every output is labelled DRAFT (a pipeline check, not a result);
  * the TEST split is refused while any query is unchecked, so nobody (including Claude) can
    look at test numbers and tune on them; tuning uses the dev split only;
  * runs on the frozen snapshot named in the queries; config, seeds, snapshot id and code hash
    are saved with every result.

Usage:
  python experiments/b_retrieval_eval.py --split dev --allow-draft          # pipeline check
  python experiments/b_retrieval_eval.py --split test --queries eval/gold/queries.jsonl
"""
from __future__ import annotations

import argparse
import hashlib
import json
import statistics
import sys
from collections import defaultdict
from datetime import datetime, timezone
from pathlib import Path

from ttwo.evaluation import stats
from ttwo.evaluation.retrieval_metrics import query_metrics
from ttwo.retrieval.search import STRATEGIES, Searcher

KEY_METRICS = ["Hit@1", "Hit@5", "Recall@10", "MRR", "nDCG@10", "EvidenceCoverage@10", "AllEvidence@10"]
SNAPSHOTS = {"f8bea7c6d220": "snap_2026-12-11b"}


def code_hash() -> str:
    h = hashlib.sha256()
    for p in sorted(Path("src/ttwo").rglob("*.py")):
        h.update(p.read_bytes())
    return h.hexdigest()[:12]


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--queries", type=Path, default=Path("eval/drafts/queries_draft.jsonl"))
    ap.add_argument("--split", choices=["dev", "test"], required=True)
    ap.add_argument("--allow-draft", action="store_true")
    ap.add_argument("--chunks", choices=["w200", "w400"], default="w200")
    ap.add_argument("--strategies", nargs="*", default=list(STRATEGIES))
    ap.add_argument("--no-expand", action="store_true", help="ablation: switch off query expansion")
    ap.add_argument("-k", type=int, default=10)
    ap.add_argument("--recency", type=float, default=None,
                    help="recency weight for no-period questions (default: the searcher's RECENCY_WEIGHT)")
    ap.add_argument("--dense-model", default="bge-small",
                    help="bge-small | bge-small+prefix | periodtwin_<tag> (models/periodtwin_<tag>)")
    a = ap.parse_args()

    qs = [json.loads(l) for l in a.queries.read_text(encoding="utf-8").splitlines() if l.strip()]
    unchecked = [q["id"] for q in qs if q.get("status") != "checked"]
    is_draft = bool(unchecked)
    if is_draft and not a.allow_draft:
        print(f"REFUSED: {len(unchecked)} queries are not checked by Anuj (e.g. {unchecked[:3]}). "
              f"Use --allow-draft for a labelled pipeline check on the dev split.")
        return 2
    if is_draft and a.split == "test":
        print("REFUSED: the test split is only evaluated after all queries are checked "
              "(prevents looking at test results while the set is still being edited).")
        return 2
    snap_ids = {q["snapshot_id"] for q in qs}
    assert len(snap_ids) == 1, f"queries refer to several snapshots: {snap_ids}"
    snapshot = SNAPSHOTS[snap_ids.pop()]
    chunk_file = f"chunks_{a.chunks}_o{40 if a.chunks == 'w200' else 60}.jsonl"

    sel = [q for q in qs if q["split"] == a.split]
    answerable = [q for q in sel if q["answerable"] and q["evidence"]]
    searcher = Searcher(snapshot=snapshot, chunk_file=chunk_file, dense_model=a.dense_model)
    searcher.expand = not a.no_expand
    if a.recency is not None:
        searcher.recency_weight = a.recency
    per_q = defaultdict(dict)          # strategy -> qid -> metrics
    details = defaultdict(list)
    latency = defaultdict(list)
    for strat in a.strategies:
        for q in answerable:
            res = searcher.search(q["query"], strat, a.k)
            ranked = [r["chunk_id"] for r in res["results"]]
            groups = [set(e["chunks"][chunk_file]) for e in q["evidence"]]
            groups = [g for g in groups if g]
            m = query_metrics(ranked, groups, ks=(1, 3, 5, 10))
            per_q[strat][q["id"]] = m
            latency[strat].append(res["latency_ms"])
            if strat == "auto":
                details["auto"].append({"id": q["id"], "type": q["type"], "query": q["query"],
                                        "weights": res["weights"], "reasons": res["reasons"],
                                        "MRR": m["MRR"], "EvidenceCoverage@10": m["EvidenceCoverage@10"],
                                        "top3": [f"{r['publisher'][:20]} {r['published']} {r['doc_type']}" for r in res["results"][:3]]})
    ids = [q["id"] for q in answerable]
    types = {q["id"]: q["type"] for q in answerable}
    summary = {}
    for strat, mq in per_q.items():
        summary[strat] = {"overall": {m: stats.bootstrap_ci([mq[i][m] for i in ids]) for m in KEY_METRICS},
                          "by_type": {t: {m: round(statistics.mean(mq[i][m] for i in ids if types[i] == t), 4)
                                          for m in ("MRR", "Hit@5", "EvidenceCoverage@10")}
                                      for t in sorted(set(types.values()))},
                          "latency_ms": {"median": statistics.median(latency[strat]),
                                         "p95": sorted(latency[strat])[max(0, int(0.95 * len(latency[strat])) - 1)]}}
    comparisons = {}
    if "auto" in per_q:
        for other in per_q:
            if other != "auto":
                comparisons[f"auto_vs_{other}"] = {m: stats.paired_bootstrap([per_q["auto"][i][m] for i in ids],
                                                                             [per_q[other][i][m] for i in ids])
                                                   for m in ("MRR", "EvidenceCoverage@10")}
    tag = "DRAFT_" if is_draft else ""
    out = {"label": "DRAFT pipeline check - queries not verified, NOT a result" if is_draft else "result",
           "run_utc": datetime.now(timezone.utc).isoformat(timespec="seconds"), "snapshot": snapshot,
           "code_hash": code_hash(), "split": a.split, "chunk_file": chunk_file, "k": a.k,
           "query_expansion": searcher.expand, "recency_weight": searcher.recency_weight, "dense_model": a.dense_model, "n_queries_in_split": len(sel), "n_evaluated": len(answerable),
           "n_not_answerable_skipped": len(sel) - len(answerable), "bootstrap": {"B": stats.B_DEFAULT, "seed": stats.SEED_DEFAULT},
           "summary": summary, "paired_comparisons": comparisons, "per_query": per_q, "auto_details": details["auto"]}
    dm = "" if a.dense_model == "bge-small" else "_" + a.dense_model.replace("+", "_")
    name = f"{tag}b_retrieval_{a.split}_{a.chunks}{'_noexpand' if a.no_expand else ''}{dm}{'' if a.recency is None else f'_rec{a.recency:g}'}.json"
    path = Path("experiments/results") / name
    path.write_text(json.dumps(out, indent=1))
    print(out["label"], f"| split={a.split} n={len(answerable)} chunks={a.chunks} expansion={searcher.expand}")
    print(f"{'strategy':<11}" + "".join(f"{m:>22}" for m in ("Hit@5", "MRR", "nDCG@10", "EvidenceCov@10")) + f"{'med ms':>8}")
    for strat in a.strategies:
        o = summary[strat]["overall"]
        cell = lambda m: f"{o[m]['mean']:.2f} [{o[m]['lo']:.2f},{o[m]['hi']:.2f}]"
        print(f"{strat:<11}" + "".join(f"{cell(m):>22}" for m in ("Hit@5", "MRR", "nDCG@10", "EvidenceCoverage@10"))
              + f"{summary[strat]['latency_ms']['median']:>8.1f}")
    for k, v in comparisons.items():
        print(f"  {k}: MRR diff {v['MRR']['diff']:+.3f} [{v['MRR']['lo']:+.3f},{v['MRR']['hi']:+.3f}] "
              f"W/L/T {v['MRR']['wins']}/{v['MRR']['losses']}/{v['MRR']['ties']}")
    print("saved", path)
    return 0


if __name__ == "__main__":
    sys.exit(main())
