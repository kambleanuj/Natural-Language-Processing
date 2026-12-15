"""Section G5: LSA dimensionality (semantic retriever without a neural model) on the dev questions.
DRAFT (dev only) while queries are unchecked. Explained variance and fit time are reported too."""
from __future__ import annotations

import json
import statistics
import sys
import time
from pathlib import Path

from ttwo.evaluation.retrieval_metrics import evidence_coverage_at_k, mrr
from ttwo.retrieval.lsa import LSAIndex

CF = "chunks_w200_o40"


def main() -> int:
    import sys
    split = sys.argv[sys.argv.index("--split") + 1] if "--split" in sys.argv else "dev"
    chunks = [json.loads(l) for l in Path(f"data/snapshots/snap_2026-12-11b/processed/{CF}.jsonl").read_text().splitlines()]
    qs = [json.loads(l) for l in Path("eval/drafts/queries_draft.jsonl").read_text().splitlines()]
    dev = [q for q in qs if q["split"] == split and q["answerable"] and q["evidence"]]
    ids, texts = [c["chunk_id"] for c in chunks], [c["title"] + "\n" + c["text"] for c in chunks]
    prefix = "" if all(q.get("status") == "checked" for q in qs) else "DRAFT_"
    suffix = "_test" if split == "test" else ""
    out = {}
    print(f"split={split} " + ("result (checked queries)" if all(q.get("status") == "checked" for q in qs) else "DRAFT"))
    for dims in (50, 100, 200, 400, 800):
        t0 = time.perf_counter()
        idx = LSAIndex(dims=dims).fit(ids, texts)
        fit = time.perf_counter() - t0
        m, cov = [], []
        for q in dev:
            groups = [set(e["chunks"][CF + ".jsonl"]) for e in q["evidence"] if e["chunks"][CF + ".jsonl"]]
            ranked = [c for c, _ in idx.search(q["query"], 10)]
            m.append(mrr(ranked, set().union(*groups))); cov.append(evidence_coverage_at_k(ranked, groups, 10))
        out[dims] = {"MRR": round(statistics.mean(m), 3), "EvidenceCov@10": round(statistics.mean(cov), 3),
                     "explained_variance": round(idx.explained_variance(), 3), "fit_s": round(fit, 1)}
        print(f"dims {dims:<4} MRR {out[dims]['MRR']:.3f}  EvidenceCov@10 {out[dims]['EvidenceCov@10']:.2f}  "
              f"explained variance {out[dims]['explained_variance']:.2f}  fit {fit:.1f}s")
    Path(f"experiments/results/{prefix}g5_lsa_dims{suffix}.json").write_text(json.dumps(out, indent=1))
    return 0


if __name__ == "__main__":
    sys.exit(main())
