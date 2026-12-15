"""Section G6: embedding model choice - retrieval quality vs speed vs size (dev, DRAFT).

Models: bge-small-en-v1.5 (33M params, 384-d, current), all-MiniLM-L6-v2 (22M, 384-d, the June
baseline), bge-base-en-v1.5 (109M, 768-d). Same chunks (200 words, no title), same router; for each
model: dense-only and auto (router with that dense model) on the dev questions; corpus encoding time,
query encoding latency, vector size. NOTE: timings were taken while an Ollama download ran in the
background (network I/O only); encoding numbers are on the Mac mini GPU (MPS).
"""
from __future__ import annotations

import json
import statistics
import sys
import time
from pathlib import Path

from ttwo.evaluation.retrieval_metrics import evidence_coverage_at_k, hit_at_k, mrr
from ttwo.retrieval.dense import MODELS
from ttwo.retrieval.search import Searcher

CF = "chunks_w200_o40"


def main() -> int:
    import sys
    split = sys.argv[sys.argv.index("--split") + 1] if "--split" in sys.argv else "dev"
    qs = [json.loads(l) for l in Path("eval/drafts/queries_draft.jsonl").read_text().splitlines()]
    dev = [q for q in qs if q["split"] == split and q["answerable"] and q["evidence"]]
    print(f"split={split} " + ("result (checked queries)" if all(q.get("status") == "checked" for q in qs) else "DRAFT"))
    prefix = "" if all(q.get("status") == "checked" for q in qs) else "DRAFT_"
    suffix = "_test" if split == "test" else ""
    out = {}
    for key in ("minilm", "bge-small", "bge-base"):
        t0 = time.perf_counter()
        s = Searcher(chunk_file=CF + ".jsonl", dense_model=key)
        enc = s.dense_encode_seconds
        qlat = []
        for q in dev:
            t1 = time.perf_counter(); s.dense.encode([q["query"]], query=True); qlat.append((time.perf_counter() - t1) * 1000)
        res = {"hf": MODELS[key][0], "revision": MODELS[key][1], "licence": MODELS[key][3],
               "dims": int(s.dense.mat.shape[1]), "vectors_MB": round(s.dense.mat.nbytes / 1e6, 1),
               "corpus_encode_s": round(enc, 1), "query_encode_ms_median": round(statistics.median(qlat), 1)}
        for strat in ("dense", "auto"):
            m, h, c = [], [], []
            for q in dev:
                groups = [set(e["chunks"][CF + ".jsonl"]) for e in q["evidence"] if e["chunks"][CF + ".jsonl"]]
                ranked = [r["chunk_id"] for r in s.search(q["query"], strat, 10)["results"]]
                rel = set().union(*groups)
                m.append(mrr(ranked, rel)); h.append(hit_at_k(ranked, rel, 5)); c.append(evidence_coverage_at_k(ranked, groups, 10))
            res[strat] = {"MRR": round(statistics.mean(m), 3), "Hit@5": round(statistics.mean(h), 3), "EvidenceCov@10": round(statistics.mean(c), 3)}
        out[key] = res
        print(f"{key:<10} {res['dims']}-d {res['vectors_MB']:5.1f} MB | encode corpus {res['corpus_encode_s']:5.1f}s, query "
              f"{res['query_encode_ms_median']:5.1f} ms | dense MRR {res['dense']['MRR']:.3f} Hit@5 {res['dense']['Hit@5']:.2f} "
              f"Cov@10 {res['dense']['EvidenceCov@10']:.2f} | auto MRR {res['auto']['MRR']:.3f} Hit@5 {res['auto']['Hit@5']:.2f} "
              f"Cov@10 {res['auto']['EvidenceCov@10']:.2f}", flush=True)
    Path(f"experiments/results/{prefix}g6_embeddings{suffix}.json").write_text(json.dumps(out, indent=1))
    return 0


if __name__ == "__main__":
    sys.exit(main())
